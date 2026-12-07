import os,sys,struct,math,shutil,subprocess as sp,urllib.request,json,time,threading,fcntl
PORT=sys.argv[1]
MODEL_URL=os.environ['MODEL_URL']
MMPROJ_URL=os.environ.get('MMPROJ_URL','')
DRAFT_MODEL_URL=os.environ.get('DRAFT_MODEL_URL','')
def _hf_token():
    # cfginit writes the effective token (cfgedit UI/params.json, else the
    # container env) to a 0600 file instead of config.yaml; the inherited env
    # is the fallback when the file is absent.
    try: t=open(os.environ.get('HF_TOKEN_FILE','/app/hf_token')).read().strip()
    except OSError: t=''
    return t or os.environ.get('HF_TOKEN','')
HF_TOKEN=_hf_token()
DOWNLOADER=os.environ.get('DOWNLOADER','aria2c')
HF_BACKEND=os.environ.get('HF_BACKEND','hf_xet')
_dl_override='/app/downloader'
if os.path.isfile(_dl_override):
    _v=open(_dl_override).read().strip()
    if _v: DOWNLOADER=_v
# aria2c exit codes where retrying is pointless
_FATAL_ARIA2C_CODES=frozenset({3,9,17,18,25})  # 404, disk full, bad auth, file open, no-resume
DOWNLOAD_MAX_ATTEMPTS=int(os.environ.get('DOWNLOAD_MAX_ATTEMPTS','10'))

def _int_setting(name,default,lo,hi,override_file=None):
    """Download tuning knob: /app/<file> (written by the editor UI) wins over the
    env var, same precedence as DOWNLOADER and CACHE_TYPE_K/V."""
    raw=''
    if override_file and os.path.isfile(override_file):
        try: raw=open(override_file).read().strip()
        except OSError: raw=''
    raw=raw or os.environ.get(name,'').strip()
    try: v=int(raw) if raw else default
    except ValueError: v=default
    return max(lo,min(hi,v))

# connections aria2c opens per file (-x/-s), and how many files are fetched at
# once when a model brings an mmproj and/or a draft model along.
DOWNLOAD_CONNECTIONS=_int_setting('DOWNLOAD_CONNECTIONS',16,1,16,'/app/download_connections')
DOWNLOAD_PARALLEL=_int_setting('DOWNLOAD_PARALLEL',1,1,8,'/app/download_parallel')
# aria2c transfer limits. The defaults are aria2's own (60 s connect, 60 s
# transfer, no minimum speed); the env vars let a slow host tighten them so a
# dead connection fails fast and the retry loop below takes over.
DOWNLOAD_CONNECT_TIMEOUT=_int_setting('DOWNLOAD_CONNECT_TIMEOUT',60,1,600)
DOWNLOAD_TIMEOUT=_int_setting('DOWNLOAD_TIMEOUT',60,1,600)
DOWNLOAD_LOWEST_SPEED=_int_setting('DOWNLOAD_LOWEST_SPEED',0,0,1<<30)  # bytes/s, 0 = off
MODEL_DIR='/models'
STATUS='/tmp/serve_status.json'
os.makedirs(MODEL_DIR,exist_ok=True)

# ---------------------------------------------------------------- status file
# The editor UI polls /tmp/serve_status.json. Alongside the single overall
# status it now carries a 'downloads' list — one entry per file with percent,
# speed and ETA — so the UI can draw a progress bar per download.
_status_lock=threading.RLock()
_status_base={'status':'idle'}
_dl_state={}
_unverified=[]  # files loaded without a hash check; kept in every status write

def _status_doc():
    d=dict(_status_base)
    if _unverified: d['unverified']=list(_unverified)
    if _dl_state:
        dls=[dict(_dl_state[k]) for k in sorted(_dl_state)]
        d['downloads']=dls
        total=sum(x.get('size_mb') or 0 for x in dls)
        done=sum(x.get('done_mb') or 0 for x in dls)
        if total: d.setdefault('pct',round(min(100.0,done*100.0/total),1))
        speed=sum(x.get('speed_mbps') or 0 for x in dls if x.get('status')=='downloading')
        if speed: d['speed_mbps']=round(speed,1)
    return d

def _flush_status():
    try: open(STATUS,'w').write(json.dumps(_status_doc()))
    except Exception: pass

def write_status(d):
    """Set the overall status. Per-file download entries are dropped once the
    model reaches the server, so finished bars don't linger in the UI."""
    global _status_base
    with _status_lock:
        _status_base=dict(d)
        if d.get('status') in ('loading','ready','idle'): _dl_state.clear()
        _flush_status()

def set_progress(key,**kw):
    with _status_lock:
        _dl_state.setdefault(key,{'name':key}).update(kw)
        _flush_status()

def _try_remove(*paths):
    for p in paths:
        try:
            if os.path.exists(p): os.remove(p)
        except: pass

def aria2_cmd(part,url):
    """aria2c command for one file written to `part`. The .part name is
    ours alone, so overwriting is safe (aria2 still resumes when its control
    file exists) and auto-renaming must stay off or a stale file would make
    aria2c write 'name.1.part' instead."""
    cmd=['aria2c',f'-x{DOWNLOAD_CONNECTIONS}',f'-s{DOWNLOAD_CONNECTIONS}',
         '-k10M','--file-allocation=none',
         '--allow-overwrite=true','--auto-file-renaming=false',
         f'--connect-timeout={DOWNLOAD_CONNECT_TIMEOUT}',f'--timeout={DOWNLOAD_TIMEOUT}',
         f'--lowest-speed-limit={DOWNLOAD_LOWEST_SPEED}',
         '--summary-interval=30','--show-console-readout=false',
         '-d',os.path.dirname(part),'-o',os.path.basename(part),url]
    if HF_TOKEN: cmd+=[f'--header=Authorization: Bearer {HF_TOKEN}']
    return cmd

def _sidecars(dest):
    """aria2 control files that mean a download was cut short."""
    return (f'{dest}.aria2',f'{dest}.part.aria2')

def _heal_startup():
    """Files left behind by a killed run: a model with an .aria2 sibling is a
    partial download that older versions wrote straight to the final path."""
    try: names=os.listdir(MODEL_DIR)
    except OSError: return
    for f in names:
        if not f.endswith('.aria2') or f.endswith('.part.aria2'): continue
        dest=os.path.join(MODEL_DIR,f[:-len('.aria2')])
        if os.path.isfile(dest):
            print(f'[serve] removing incomplete download: {os.path.basename(dest)}',flush=True)
        _try_remove(dest,dest+'.aria2')

_heal_startup()

class _LinkedSize(urllib.request.HTTPRedirectHandler):
    """HuggingFace answers the HEAD with a 302 carrying X-Linked-Size (the real
    file size); the redirect target's own Content-Length is the fallback."""
    linked=None
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        v=headers.get('X-Linked-Size')
        if v and v.isdigit(): self.linked=int(v)
        return super().redirect_request(req,fp,code,msg,headers,newurl)

def remote_size(url):
    try:
        req=urllib.request.Request(url,method='HEAD')
        if HF_TOKEN: req.add_header('Authorization',f'Bearer {HF_TOKEN}')
        h=_LinkedSize()
        with urllib.request.build_opener(h).open(req,timeout=15) as r:
            if h.linked: return h.linked
            cl=r.headers.get('Content-Length')
            return int(cl) if cl else None
    except: return None

# ------------------------------------------------------------ download progress
_incomplete_owner={}

def _hf_partial_bytes(key,t0):
    """Bytes huggingface_hub has written so far. It fills a *.incomplete file
    under /models/.cache before moving it into place, so the destination path
    stays empty until the very end. Each .incomplete file is claimed by the
    first download that sees it, which keeps parallel downloads from counting
    each other's bytes."""
    total=0
    for root,_,files in os.walk(os.path.join(MODEL_DIR,'.cache')):
        for f in files:
            if not f.endswith('.incomplete'): continue
            p=os.path.join(root,f)
            owner=_incomplete_owner.get(p)
            if owner is None:
                try:
                    if os.path.getmtime(p)<t0-5: continue  # leftover from an earlier run
                except OSError: continue
                _incomplete_owner[p]=owner=key
            if owner!=key: continue
            try: total+=os.path.getsize(p)
            except OSError: pass
    return total

class Progress:
    """Samples the growing file on disk and publishes percent/speed/ETA.

    Polling the file is downloader-agnostic: aria2c writes straight to the
    destination, huggingface_hub to a .incomplete file, and both are covered
    without parsing either tool's console output."""
    def __init__(self,key,dest,size_bytes):
        self.key=key; self.dest=dest; self.size=size_bytes or 0
        self._stop=threading.Event(); self._thread=None
        self._t0=time.time(); self._last=(self._t0,self._bytes()); self._speed=0.0

    def _bytes(self):
        try:
            if os.path.isfile(self.dest): return os.path.getsize(self.dest)
        except OSError: pass
        return _hf_partial_bytes(self.key,self._t0)

    def sample(self):
        now=time.time(); done=self._bytes()
        pt,pd=self._last
        dt=now-pt
        if dt>=1:
            inst=max(0.0,(done-pd))/dt/1048576
            # smooth so a bursty connection doesn't make the ETA jump around
            self._speed=inst if self._speed==0 else self._speed*0.6+inst*0.4
            self._last=(now,done)
        pct=round(min(100.0,done*100.0/self.size),1) if self.size else None
        eta=None
        if self.size and self._speed>0.05 and done<self.size:
            eta=int((self.size-done)/(self._speed*1048576))
        set_progress(self.key,done_mb=done//1048576,size_mb=self.size//1048576,
                     pct=pct,speed_mbps=round(self._speed,1),eta_s=eta,
                     elapsed_s=int(now-self._t0))

    def _run(self):
        while not self._stop.wait(2):
            try: self.sample()
            except Exception: pass

    def start(self):
        self._thread=threading.Thread(target=self._run,daemon=True); self._thread.start()
        return self

    def stop(self,status=None):
        self._stop.set()
        if self._thread: self._thread.join(timeout=3)
        try: self.sample()
        except Exception: pass
        if status:
            done=self._bytes()
            set_progress(self.key,status=status,speed_mbps=0,eta_s=None,
                         pct=100.0 if status=='done' else None if not self.size else round(min(100.0,done*100.0/self.size),1))

def _is_active(fp):
    try:
        pid=int(open(fp+'.pid').read())
        return os.path.exists(f'/proc/{pid}')
    except: return False

# Disk accounting is shared: with parallel downloads several threads may need to
# evict at once, and each must see what the others still have left to write.
_space_lock=threading.Lock()
_reserved={}

def _outstanding():
    total=0
    for dest,size in _reserved.items():
        try: have=os.path.getsize(dest) if os.path.isfile(dest) else 0
        except OSError: have=0
        total+=max(0,size-have)
    return total

def ensure_space(needed_bytes,keep):
    with _space_lock:
        needed_bytes=max(needed_bytes,_outstanding())
        free=shutil.disk_usage(MODEL_DIR).free
        print(f'[serve] disk: {free//1048576}MB free, need {needed_bytes//1048576}MB',flush=True)
        if free>=needed_bytes*1.1: return
        print(f'[serve] insufficient space — evicting old models',flush=True)
        for allow_active in (False,True):
            for f in sorted(os.listdir(MODEL_DIR)):
                fp=os.path.join(MODEL_DIR,f)
                if fp in keep or not os.path.isfile(fp) or not f.endswith('.gguf'): continue
                if not allow_active and _is_active(fp): continue
                sz=os.path.getsize(fp)
                os.remove(fp)
                try: os.remove(fp+'.pid')
                except: pass
                print(f'[serve] evicted {f} ({sz//1048576}MB, was_active={allow_active})',flush=True)
                if shutil.disk_usage(MODEL_DIR).free>=needed_bytes*1.1: break
            if shutil.disk_usage(MODEL_DIR).free>=needed_bytes*1.1: break
        print(f'[serve] disk after eviction: {shutil.disk_usage(MODEL_DIR).free//1048576}MB free',flush=True)

def dl(url,keep):
    """Download under a per-file lock, so a second serve.py fetching the same
    file waits here and then finds it cached."""
    import hashlib
    name=url.split('/')[-1]
    dest=f'{MODEL_DIR}/{hashlib.md5(url.encode()).hexdigest()[:8]}_{name}'
    with open(dest+'.lock','a+') as lk:
        try: fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:
            print(f'[serve] waiting for concurrent download of {name}',flush=True)
            fcntl.flock(lk,fcntl.LOCK_EX)
        return _dl_locked(url,keep,name,dest)

# ------------------------------------------------------- download verification
# dlverify sits next to this script (init.sh fetches it into /tmp too). Without
# it every download is used unverified, loudly, rather than stopping the box.
try: import dlverify
except ImportError: dlverify=None
MODEL_SHA256=os.environ.get('MODEL_SHA256','').strip()  # models.json `sha256`, non-HF MODEL_URL only

def _verify_mark(dest):
    """Exists from the start of a download until its hash check passes, so a
    run killed mid-check re-checks the file instead of trusting it as cached.
    An unverified file keeps it: each boot retries the lookup and warns."""
    return dest+'.verify'

def _dl_locked(url,keep,name,dest):
    dest,fresh=_fetch(url,keep,name,dest)
    mark=_verify_mark(dest)
    if not fresh and not os.path.exists(mark): return dest
    if dlverify is None:
        print(f'[serve] WARNING: {name} is UNVERIFIED: dlverify.py is missing. Loading it anyway.',flush=True)
        result='unverified'
    else:
        def status(phase,done,size):
            pct=round(done*100.0/size,1) if size else None
            set_progress(name,status=phase,pct=pct,done_mb=done//1048576,size_mb=size//1048576,speed_mbps=0,eta_s=None)
            if done==0: write_status({'status':phase,'model':name,'ts':int(time.time())})
        def redownload():
            open(mark,'a').close()
            _fetch(url,keep,name,dest)
        try:
            result=dlverify.verify(dest,url,MODEL_DIR,redownload,token=HF_TOKEN,
                                   override=MODEL_SHA256 if url==MODEL_URL else '',status=status,
                                   log=lambda m:print(m.replace('[verify]','[serve]',1),flush=True))
        except Exception as e:
            _try_remove(mark)
            if not isinstance(e,dlverify.HashMismatch): raise
            print(f'[serve] ERROR: {e}',flush=True)
            set_progress(name,status='error',error=str(e))
            write_status({'status':'error','model':name,'error':str(e),'ts':int(time.time())})
            raise
    # an unverified file keeps its marker, so every boot asks the Hub again
    # (and hashes once it answers) and repeats the UNVERIFIED warning
    if result!='unverified': _try_remove(mark)
    sz_mb=os.path.getsize(dest)//1048576
    if result=='unverified':
        with _status_lock:
            if name not in _unverified: _unverified.append(name)
    set_progress(name,status='done',pct=100.0,done_mb=sz_mb,size_mb=sz_mb,verify=result)
    write_status({'status':'downloaded','model':name,'size_mb':sz_mb,'verify':result,'ts':int(time.time())})
    return dest

def _fetch(url,keep,name,dest):
    """Download `url` to `dest` unless a complete copy is cached. Returns
    (dest, fresh) where fresh means a download actually ran."""
    part=dest+'.part'
    sz=remote_size(url)
    # cached only if complete: no control file, and the size matches when known
    if (os.path.isfile(dest) and not any(os.path.exists(c) for c in _sidecars(dest))
            and (not sz or os.path.getsize(dest)==sz)):
        print(f'[serve] cached: {name}',flush=True)
        sz_mb=os.path.getsize(dest)//1048576
        set_progress(name,status='cached',pct=100.0,done_mb=sz_mb,size_mb=sz_mb)
        write_status({'status':'cached','model':name,'ts':int(time.time())})
        return dest,False
    if os.path.exists(dest):
        print(f'[serve] {name} is incomplete or the wrong size, downloading again',flush=True)
    _try_remove(dest,f'{dest}.aria2')
    # a .part resumes only with its control file; without one aria2c would
    # write a renamed copy next to it
    if not os.path.exists(f'{part}.aria2'): _try_remove(part)
    open(_verify_mark(dest),'a').close()
    sz_mb=sz//1048576 if sz else 0
    if sz:
        _reserved[part]=sz
        ensure_space(sz,keep)
    else: print(f'[serve] could not determine remote size for {name}, proceeding',flush=True)
    print(f'[serve] downloading: {name} ({sz_mb}MB) via {DOWNLOADER} x{DOWNLOAD_CONNECTIONS}',flush=True)
    set_progress(name,status='downloading',size_mb=sz_mb,done_mb=0,
                 pct=0.0 if sz else None,speed_mbps=0,eta_s=None,
                 attempt=1,max_attempts=DOWNLOAD_MAX_ATTEMPTS)
    write_status({'status':'downloading','model':name,'size_mb':sz_mb,'ts':int(time.time())})

    import pty,select,errno

    class StallError(Exception): pass

    def _cleanup(): _try_remove(dest,*_sidecars(dest),part)

    def run_streaming(cmd,stall_timeout=120):
        out_r,out_w=pty.openpty()
        proc=sp.Popen(cmd,stdout=out_w,stderr=out_w)
        os.close(out_w)
        buf=b''; last_output=[time.time()]; t_start=time.time()

        def watchdog():
            while proc.poll() is None:
                time.sleep(5)
                if time.time()-last_output[0]>stall_timeout:
                    print(f'[dl {name}] stalled for {stall_timeout}s — killing',flush=True)
                    proc.kill()
                    return
        wt=threading.Thread(target=watchdog,daemon=True); wt.start()

        def maybe_heartbeat():
            if time.time()-last_output[0]>60:
                elapsed=int(time.time()-t_start)
                print(f'[dl {name}] ... still downloading ({elapsed}s elapsed)',flush=True)
                last_output[0]=time.time()

        while True:
            try:
                rlist,_,_=select.select([out_r],[],[],5)
                if rlist:
                    chunk=os.read(out_r,4096)
                    if chunk:
                        buf+=chunk
                        while b'\n' in buf or b'\r' in buf:
                            for sep in (b'\n',b'\r'):
                                if sep in buf:
                                    line,buf=buf.split(sep,1)
                                    text=line.decode('utf-8','replace').strip()
                                    if text:
                                        print(f'[dl {name}] {text}',flush=True)
                                        last_output[0]=time.time()
                                    break
                else:
                    maybe_heartbeat()
            except OSError as e:
                if e.errno!=errno.EIO: raise
                break
            if proc.poll() is not None:
                try:
                    while True:
                        chunk=os.read(out_r,4096)
                        if not chunk: break
                        buf+=chunk
                except OSError: pass
                break
        os.close(out_r)
        rc=proc.wait()
        wt.join(timeout=1)
        if buf.strip(): print(f'[dl {name}] {buf.decode("utf-8","replace").strip()}',flush=True)
        if rc<0: raise StallError(f'download stalled after {stall_timeout}s of silence')
        if rc!=0:
            safe=[c if not c.startswith('--header=Authorization') else '--header=Authorization: Bearer [REDACTED]' for c in cmd]
            raise sp.CalledProcessError(rc,safe)

    prog=Progress(name,part,sz).start()
    delay=30; last_exc=None
    try:
        for attempt in range(1,DOWNLOAD_MAX_ATTEMPTS+1):
            if attempt>1:
                print(f'[serve] attempt {attempt}/{DOWNLOAD_MAX_ATTEMPTS}: {name}',flush=True)
                set_progress(name,status='downloading',attempt=attempt,max_attempts=DOWNLOAD_MAX_ATTEMPTS)
                write_status({'status':'downloading','model':name,'size_mb':sz_mb,
                              'attempt':attempt,'ts':int(time.time())})
            try:
                if DOWNLOADER=='hf':
                    rem=url.removeprefix('https://huggingface.co/')
                    parts=rem.split('/'); repo='/'.join(parts[:2]); rev=parts[3]; fname='/'.join(parts[4:])
                    if HF_BACKEND=='hf_transfer':
                        os.environ['HF_HUB_ENABLE_HF_TRANSFER']='1'
                    else:
                        os.environ['HF_XET_HIGH_PERFORMANCE']='1'
                    print(f'[serve] hf_hub_download {repo} {fname}',flush=True)
                    try: from huggingface_hub import hf_hub_download as _hfdl
                    except ImportError:
                        sp.run(['pip','install','-q','huggingface_hub','--break-system-packages'],check=True)
                        from huggingface_hub import hf_hub_download as _hfdl
                    out=_hfdl(repo_id=repo,filename=fname,revision=rev,local_dir=MODEL_DIR,token=HF_TOKEN or None)
                    if out and out!=dest and os.path.isfile(out) and not os.path.isfile(dest):
                        os.rename(out,dest)
                else:
                    cmd=aria2_cmd(part,url)
                    run_streaming(cmd)
                    have=os.path.getsize(part) if os.path.isfile(part) else -1
                    if have<0 or os.path.exists(f'{part}.aria2') or (sz and have!=sz):
                        _try_remove(part,f'{part}.aria2')
                        raise StallError(f'download incomplete ({have} of {sz or "?"} bytes)')
                    os.replace(part,dest)
                last_exc=None; break  # success

            except StallError as e:
                last_exc=e
                if attempt>=DOWNLOAD_MAX_ATTEMPTS:
                    _cleanup(); break
                if attempt==DOWNLOAD_MAX_ATTEMPTS-1:
                    # penultimate attempt: clear control file so next is a fresh start
                    _try_remove(part,f'{part}.aria2')
                    print(f'[serve] STALL attempt {attempt}: cleared control file, fresh start next',flush=True)
                else:
                    print(f'[serve] STALL attempt {attempt}: resuming in {delay}s',flush=True)
                set_progress(name,status='retrying',attempt=attempt,max_attempts=DOWNLOAD_MAX_ATTEMPTS,
                             reason='stall',retry_in=delay,speed_mbps=0,eta_s=None)
                write_status({'status':'retrying','model':name,'attempt':attempt,
                              'max_attempts':DOWNLOAD_MAX_ATTEMPTS,'reason':'stall',
                              'retry_in':delay,'ts':int(time.time())})
                time.sleep(delay); delay=min(delay*2,300)

            except sp.CalledProcessError as e:
                last_exc=e; rc=e.returncode
                if DOWNLOADER=='hf' or attempt>=DOWNLOAD_MAX_ATTEMPTS:
                    _cleanup(); break
                if rc in _FATAL_ARIA2C_CODES:
                    # aria2c can't reach the file (404/auth/etc) — try hf CLI as fallback
                    print(f'[serve] aria2c fatal rc={rc} for {name}, trying hf fallback',flush=True)
                    _cleanup()
                    try:
                        rem=url.removeprefix('https://huggingface.co/')
                        hf_parts=rem.split('/'); hf_repo='/'.join(hf_parts[:2]); hf_rev=hf_parts[3]; hf_fname='/'.join(hf_parts[4:])
                        os.environ['HF_XET_HIGH_PERFORMANCE']='1'
                        print(f'[serve] hf_hub_download fallback {hf_repo} {hf_fname}',flush=True)
                        try: from huggingface_hub import hf_hub_download as _hfdl
                        except ImportError:
                            sp.run(['pip','install','-q','huggingface_hub','--break-system-packages'],check=True)
                            from huggingface_hub import hf_hub_download as _hfdl
                        out=_hfdl(repo_id=hf_repo,filename=hf_fname,revision=hf_rev,local_dir=MODEL_DIR,token=HF_TOKEN or None)
                        if out and out!=dest and os.path.isfile(out) and not os.path.isfile(dest):
                            os.rename(out,dest)
                        last_exc=None; break
                    except Exception as hf_e:
                        print(f'[serve] hf fallback also failed: {hf_e}',flush=True)
                        last_exc=hf_e; break
                print(f'[serve] error attempt {attempt} (rc={rc}): retrying in {delay}s',flush=True)
                set_progress(name,status='retrying',attempt=attempt,max_attempts=DOWNLOAD_MAX_ATTEMPTS,
                             reason=f'exit {rc}',retry_in=delay,speed_mbps=0,eta_s=None)
                write_status({'status':'retrying','model':name,'attempt':attempt,
                              'max_attempts':DOWNLOAD_MAX_ATTEMPTS,'reason':f'exit {rc}',
                              'retry_in':delay,'ts':int(time.time())})
                time.sleep(delay); delay=min(delay*2,300)

            except Exception as e:
                last_exc=e; _cleanup(); break  # unexpected — don't retry
    finally:
        prog.stop('error' if last_exc is not None else 'done')
        _reserved.pop(part,None)

    if last_exc is not None:
        print(f'[serve] ERROR downloading {name}: {last_exc}',flush=True)
        write_status({'status':'error','model':name,'error':str(last_exc),'ts':int(time.time())})
        raise last_exc
    final_mb=os.path.getsize(dest)//1048576 if os.path.isfile(dest) else sz_mb
    print(f'[serve] downloaded: {name} ({final_mb}MB)',flush=True)
    set_progress(name,status='done',pct=100.0,done_mb=final_mb,size_mb=final_mb)
    write_status({'status':'downloaded','model':name,'size_mb':final_mb,'ts':int(time.time())})
    return dest,True

def dl_all(urls,keep):
    """Fetch every URL, up to DOWNLOAD_PARALLEL at a time. A model with an
    mmproj and a draft model is three separate files; on a fast link fetching
    them together is markedly quicker than one after another."""
    urls=[u for u in urls if u and u!='null']
    if not urls: return {}
    if DOWNLOAD_PARALLEL<=1 or len(urls)==1:
        return {u:dl(u,keep) for u in urls}
    from concurrent.futures import ThreadPoolExecutor
    workers=min(DOWNLOAD_PARALLEL,len(urls))
    print(f'[serve] downloading {len(urls)} files, {workers} at a time',flush=True)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures=[(u,ex.submit(dl,u,keep)) for u in urls]
        return {u:f.result() for u,f in futures}  # first failure propagates

import hashlib as _hl
keep={f'{MODEL_DIR}/{_hl.md5(u.encode()).hexdigest()[:8]}_{u.split("/")[-1]}' for u in [MODEL_URL,MMPROJ_URL,DRAFT_MODEL_URL] if u and u!='null'}
_want=[MODEL_URL]
if MMPROJ_URL and MMPROJ_URL not in ('','null'): _want.append(MMPROJ_URL)
if DRAFT_MODEL_URL and DRAFT_MODEL_URL not in ('','null') and os.environ.get('NO_MTP','0')!='1':
    _want.append(DRAFT_MODEL_URL)
_paths=dl_all(_want,keep)
mp=_paths[MODEL_URL]
mmp=_paths.get(MMPROJ_URL,'') if MMPROJ_URL in _want else ''
dmp=_paths.get(DRAFT_MODEL_URL,'') if DRAFT_MODEL_URL in _want else ''


TM={0:('<B',1),1:('<b',1),2:('<H',2),3:('<h',2),4:('<I',4),5:('<i',4),6:('<f',4),7:('<?',1),8:(None,None),9:(None,None),10:('<Q',8),11:('<q',8),12:('<d',8)}
rs=lambda f:f.read(struct.unpack('<Q',f.read(8))[0]).decode('utf-8','replace')
def sv(f,t):
    if t==8:f.seek(struct.unpack('<Q',f.read(8))[0],1)
    elif t==9:
        at=struct.unpack('<I',f.read(4))[0];al=struct.unpack('<Q',f.read(8))[0];[sv(f,at) for _ in range(al)]
    elif t in TM:f.seek(TM[t][1],1)
def rv(f,t):
    if t==8:return rs(f)
    if t==9:
        at=struct.unpack('<I',f.read(4))[0];al=struct.unpack('<Q',f.read(8))[0];return [rv(f,at) for _ in range(al)]
    return struct.unpack(TM[t][0],f.read(TM[t][1]))[0]
def pg(path):
    arch='llama'
    with open(path,'rb') as f:
        assert f.read(4)==b'GGUF';f.read(4);f.read(8);kv=struct.unpack('<Q',f.read(8))[0]
        for _ in range(min(kv,30)):
            try:
                k=rs(f);vt=struct.unpack('<I',f.read(4))[0]
                if k=='general.architecture':arch=rv(f,vt);break
                else:sv(f,vt)
            except:break
    W={f'{arch}.{s}' for s in ['block_count','attention.head_count','attention.head_count_kv','embedding_length','feed_forward_length','attention.layer_count','context_length','mtp_depth','attention.key_length','attention.value_length','attention.key_length_swa','attention.value_length_swa','attention.sliding_window','attention.sliding_window_pattern']}
    meta={'general.architecture':arch}
    with open(path,'rb') as f:
        f.read(4);f.read(4);f.read(8);kv=struct.unpack('<Q',f.read(8))[0]
        for _ in range(kv):
            try:
                k=rs(f);vt=struct.unpack('<I',f.read(4))[0]
                if k in W:meta[k]=rv(f,vt)
                else:sv(f,vt)
                if len(meta)==len(W)+1:break
            except:break
    return meta,arch
def kv_layout(meta,arch,nl,hd,nk):
    """Per-layer KV geometry as (full_elems, swa_elems, n_swa), elements per token
    summed over the full-attention layers and over the sliding-window layers
    (n_head_kv * (key_len + value_len) per layer); None when the GGUF carries no
    per-layer keys (no sliding_window_pattern, no key_length_swa, scalar
    head_count_kv), in which case the caller keeps the flat formula.
    head_count_kv may be a per-layer array (verified 2026-11-25: llama.cpp reads
    it with get_key_or_arr at llama-model.cpp:1680, and the Pantheon GGUF carries
    one; sliding_window_pattern is a bool array read by src/models/gemma4.cpp);
    a scalar applies to every layer. See docs/gemma4-kv-primer.md.
    Note (code reading only, 2026-11-25): Gemma4 full layers have no attn_v
    tensor (attention_k_eq_v), yet llama-kv-cache.cpp still allocates a V cache
    for them, so counting separate K and V here is conservative, not an error."""
    g=lambda k:meta.get(f'{arch}.{k}')
    hkv=g('attention.head_count_kv');pat=g('attention.sliding_window_pattern')
    kls=g('attention.key_length_swa');vls=g('attention.value_length_swa')
    if not isinstance(hkv,(list,tuple)) and not isinstance(pat,(list,tuple)) and kls is None and vls is None: return None
    kl=int(g('attention.key_length') or hd);vl=int(g('attention.value_length') or kl)
    kls=int(kls or kl);vls=int(vls or kls)
    heads=[int(x) for x in hkv] if isinstance(hkv,(list,tuple)) else [int(hkv if hkv is not None else nk)]*nl
    heads=(heads+[heads[-1]]*nl)[:nl] if heads else [nk]*nl
    swa=[bool(x) for x in pat] if isinstance(pat,(list,tuple)) else [False]*nl
    swa=(swa+[False]*nl)[:nl]
    full=sum(h*(kl+vl) for h,s in zip(heads,swa) if not s)
    win=sum(h*(kls+vls) for h,s in zip(heads,swa) if s)
    return full,win,int(g('attention.sliding_window') or 0)

def kv_ctx_budget(kv_bytes,layout,eb,ub,nl,nkv,nk,hd,swa_full=False,slots=1):
    """Total context (all slots) that kv_bytes of VRAM holds. Flat formula
    (every layer caches every token) without a layout. With one: full-attention
    layers cost full_elems*eb per token of ctx; sliding-window layers keep a
    fixed cell count per llama-kv-cache-iswa.cpp,
    min(ctx, GGML_PAD(n_swa*n_seq_max+n_ubatch,256)) with n_seq_max=slots under
    the unified cache, which is a fixed overhead rather than a per-token cost.
    --swa-full makes them scale with ctx like the full layers."""
    if layout is None: return max(0,int(kv_bytes/(2*nkv*nk*hd*eb)))
    full,win,n_swa=layout
    if swa_full or n_swa<=0: return max(0,int(kv_bytes/((full+win)*eb)))
    cells=-(-(n_swa*slots+ub)//256)*256
    return max(0,int((kv_bytes-win*eb*cells)/(full*eb))) if full else 0

def find_binary():
    for p in ['/app/llama-server','/llama-server']:
        if os.path.isfile(p) and os.access(p,os.X_OK):return p
    r=shutil.which('llama-server')
    if r:return r
    raise RuntimeError('llama-server not found in /app, /, or PATH')

def _smi_vrams(retries=5,delay=3):
    best=[];prev=None
    for attempt in range(retries):
        try:
            r=sp.run(['nvidia-smi','--query-gpu=memory.total','--format=csv,noheader,nounits'],
                     capture_output=True,text=True,timeout=10)
            if r.returncode==127 or 'No such file' in r.stderr:
                # e.g. a vast.ai wrapper script whose nvidia-smi.real is missing
                print(f'[serve] nvidia-smi unusable: {r.stderr.strip()[:200]}',flush=True); return []
            parsed=[int(x) for x in r.stdout.strip().split('\n') if x.strip()]
            print(f'[serve] nvidia-smi attempt {attempt+1}/{retries}: {parsed}',flush=True)
            if len(parsed)>len(best): best=parsed
            if parsed and parsed==prev:
                print(f'[serve] GPU count stable at {len(best)}',flush=True); break
            prev=parsed
        except FileNotFoundError:
            print('[serve] nvidia-smi not found',flush=True); return []
        except Exception as e:
            print(f'[serve] nvidia-smi attempt {attempt+1}/{retries} failed: {e}',flush=True)
            prev=None
        if attempt<retries-1:
            print(f'[serve] retrying GPU detection in {delay}s...',flush=True)
            time.sleep(delay)
    return best

def _nvml_vrams():
    """Total MiB per GPU straight from NVML (libnvidia-ml, part of the driver),
    for when the nvidia-smi binary is missing or broken."""
    import ctypes
    nv=None
    for name in ('libnvidia-ml.so.1','libnvidia-ml.so'):
        try: nv=ctypes.CDLL(name); break
        except OSError: pass
    if nv is None or nv.nvmlInit_v2()!=0: return []
    class _Mem(ctypes.Structure):
        _fields_=[('total',ctypes.c_ulonglong),('free',ctypes.c_ulonglong),('used',ctypes.c_ulonglong)]
    out=[]
    try:
        n=ctypes.c_uint()
        if nv.nvmlDeviceGetCount_v2(ctypes.byref(n))!=0: return []
        for i in range(n.value):
            h=ctypes.c_void_p();m=_Mem()
            if nv.nvmlDeviceGetHandleByIndex_v2(i,ctypes.byref(h))!=0: continue
            if nv.nvmlDeviceGetMemoryInfo(h,ctypes.byref(m))!=0: continue   # unified memory: not supported
            out.append(int(m.total//1048576))
    finally: nv.nvmlShutdown()
    return out

def parse_list_devices(text):
    """MiB per device from `llama-server --list-devices`, whose lines look like
    '  CUDA0: NVIDIA H100 80GB HBM3 (81008 MiB, 80484 MiB free)'."""
    import re
    return [int(m.group(1)) for m in re.finditer(r'^\s*\w+\d+: .*\((\d+) MiB, \d+ MiB free\)\s*$',text,re.M)]

def _llama_vrams():
    try:
        r=sp.run([find_binary(),'--list-devices'],capture_output=True,text=True,timeout=120)
        return parse_list_devices(r.stdout+'\n'+r.stderr)
    except Exception as e:
        print(f'[serve] llama-server --list-devices failed: {e}',flush=True); return []

def _gpu_names():
    """GPU model names (best effort, nvidia-smi only); [] when unreadable."""
    try:
        r=sp.run(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],capture_output=True,text=True,timeout=10)
        return [x.strip() for x in r.stdout.splitlines() if x.strip()] if r.returncode==0 else []
    except Exception: return []

def quant_from_name(name):
    """Quantisation label from a GGUF file name ('...Q6_K.gguf' -> 'Q6_K',
    'IQ4_XS', 'BF16', 'F16'); '' when the name has none."""
    import re
    m=re.search(r'(?<![A-Za-z0-9])((?:IQ|Q)\d(?:_[A-Z0-9]+)*|BF16|F16|F32)(?![A-Za-z0-9])',name,re.I)
    return m.group(1).upper() if m else ''

def _detect_vrams():
    """MiB per GPU. VRAM_MB (one number, or one per GPU comma-separated) wins;
    otherwise nvidia-smi, then NVML, then llama-server --list-devices."""
    raw=os.environ.get('VRAM_MB','').strip()
    if raw:
        try:
            v=[int(float(x)) for x in raw.split(',') if x.strip()]
            print(f'[serve] VRAM from VRAM_MB: {v} MiB',flush=True); return v
        except ValueError: print(f'[serve] warn: bad VRAM_MB={raw!r}, detecting instead',flush=True)
    for name,fn in (('nvidia-smi',_smi_vrams),('NVML',_nvml_vrams),('llama-server --list-devices',_llama_vrams)):
        try: v=fn()
        except Exception as e: print(f'[serve] {name} failed: {e}',flush=True); v=[]
        if v:
            print(f'[serve] detected {len(v)} GPU(s) via {name}: {v} MiB  total={sum(v)} MiB',flush=True); return v
    print('[serve] warn: no GPU memory detected (nvidia-smi, NVML, llama-server) — set VRAM_MB',flush=True)
    return []

vrams=_detect_vrams()
tv=sum(vrams)
meta,arch=pg(mp);P=lambda k,d:meta.get(f'{arch}.{k}',d)
scalar=lambda v:int(v[0]) if isinstance(v,(list,tuple)) else int(v)
nl=scalar(P('block_count',32));nkv=scalar(P('attention.layer_count',nl))
nh=scalar(P('attention.head_count',32));nk=scalar(P('attention.head_count_kv',8))
ed=scalar(P('embedding_length',4096));ffn=scalar(P('feed_forward_length',ed*4));hd=ed//nh
ct=os.environ.get('CACHE_TYPE_K','q8_0');ctv=os.environ.get('CACHE_TYPE_V','q8_0')
_ct_override='/app/cache_type'
if os.path.isfile(_ct_override):
    _v=open(_ct_override).read().strip()
    if _v: ct=ctv=_v
ct_auto=(ct=='auto' or ctv=='auto')
if ct_auto: ct=ctv='q8_0'   # placeholder until the budget is known (choose_cache_type below)
cf=float(os.environ.get('COMPUTE_FRACTION','0.12'))
# Bytes per element. Q8_0 = 34 B per 32 elements (1.0625) is UNVERIFIED: from
# general ggml knowledge, block_q8_0 was not read (checked 2026-11-25).
EB={'f16':2.0,'q8_0':1.0625,'q4_0':0.5,'q4_1':0.5625,'f32':4.0,'q5_0':0.625,'q5_1':0.6875}
eb=EB.get(ct,2.0)
def choose_cache_type(ctx_at,f16_min,q8_min):
    """Cache type for CACHE_TYPE_*=auto: the most precise of f16, q8_0, q4_0
    whose planned total ctx (ctx_at(type)) reaches its minimum; q4_0 otherwise.
    The minimums are policy, UNVERIFIED (no measurement behind them)."""
    if ctx_at('f16')>=f16_min: return 'f16'
    if ctx_at('q8_0')>=q8_min: return 'q8_0'
    return 'q4_0'
def offload_plan(nl,wm,other_mb,cap_mb,min_kv_mb):
    """(gpu_layers, fraction of the weights on the GPU). Everything (99, 1.0)
    when weights + other + min_kv_mb fit under cap_mb; otherwise only the layers
    that fit beside min_kv_mb, layers taken as nl equal shares of the weights
    (the output layer is ignored: UNVERIFIED approximation), never fewer than 0."""
    room=cap_mb-other_mb-min_kv_mb
    if wm<=room: return 99,1.0
    frac=max(0.0,room)/wm
    return int(nl*frac),frac
MIN_KV_MB=2048   # KV + slack that a partial offload keeps on the GPU. Provisional, UNVERIFIED
wm=os.path.getsize(mp)/1048576*1.05
pm2=os.path.getsize(mmp)/1048576*1.02 if mmp and os.path.isfile(mmp) else 0
pdraft=os.path.getsize(dmp)/1048576*1.05 if dmp and os.path.isfile(dmp) else 0
def _embed_reserve_mb():
    """VRAM already claimed by the always-on embeddings sidecar (embed.py), so
    the chat model's budget doesn't count memory it can't actually have.
    Returns 0 when the embedder is CPU-only or not running."""
    try:
        d=json.loads(open('/tmp/embed_status.json').read())
        if d.get('status') in ('loading','ready'): return float(d.get('vram_mb') or 0)
    except Exception: pass
    return 0.0
pembed=_embed_reserve_mb()
if pembed: print(f'[serve] reserving {pembed:.0f}MB VRAM for embeddings sidecar',flush=True)
def _co_reserve_mb():
    """VRAM left free for a media model that may run beside this one. cfginit
    sets CO_RESERVE_MB on <rp>@co variants to the largest static need_mm of the
    media allowed with that RP (spec-v2 2.3, Q18a). 0 = plan for the whole GPU."""
    raw=os.environ.get('CO_RESERVE_MB','').strip()
    try: return max(0.0,float(raw)) if raw else 0.0
    except ValueError: print(f'[serve] warn: bad CO_RESERVE_MB={raw!r}, reserving nothing',flush=True); return 0.0
pco=_co_reserve_mb()
if pco: print(f'[serve] reserving {pco:.0f}MB VRAM for a coexisting media model',flush=True)
# 2.3: a coexisting RP must keep at least this much context, else it should swap
CO_MIN_RP_CTX=16384
def co_ctx_ok(ctx_budget,reserve): return not reserve or ctx_budget>=CO_MIN_RP_CTX
BATCH_CAP=4096
def batch_cap(ctx,ub,vmin=None):
    """--batch-size: never above the cap, never below ubatch, never above ctx.
    llama.cpp splits a batch into ubatches, so a batch of ctx tokens buys no speed
    (RUN-1 passed 1,238,016) and only inflates per-batch buffers. The cap is
    BATCH_CAP (4096) on a card of 24 GiB or more (vmin = smallest card, MiB) and
    shrinks on small cards: 2048 from 12 GiB, else 1024. The tiers are policy,
    UNVERIFIED (not measured on a GPU)."""
    cap=BATCH_CAP if vmin is None or vmin>=24000 else min(BATCH_CAP,2048) if vmin>=12000 else min(BATCH_CAP,1024)
    return min(ctx,max(ub,cap))
def tensor_split(vrams,extra0_mb):
    """--tensor-split fractions: proportional to VRAM, but GPU 0 also holds the
    mmproj and the draft model (extra0_mb: weights + compute), so its share is
    reduced by that, floored at 10% of its VRAM. extra0_mb=0: plain v/total."""
    w=[max(v-(extra0_mb if i==0 else 0),0.1*v) for i,v in enumerate(vrams)]
    t=sum(w);return [x/t for x in w]
def draft_compute_bytes(nh,ffn,ub,safety):
    """Compute buffer reserved for the MTP/draft context, which allocates its own
    graph at the same ubatch. Uses the target's nh/ffn as a conservative stand-in
    for the draft's (UNVERIFIED: not measured on a GPU, see docs/known-issues.md)."""
    return max(nh*ub*ub*4,2*ffn*ub*4)*safety
ndev=max(len(vrams),1);rem=(tv*0.88-wm-pm2-pdraft-pembed-pco)*1048576
SAFETY=3.0;cpd=max(0.0,rem)*cf/ndev
if cpd>0:
    ub_attn=math.sqrt(cpd/(nh*4*SAFETY));ub_ffn=cpd/(2*ffn*4*SAFETY)
    ub=2**int(math.log2(max(256,min(2048,min(ub_attn,ub_ffn)))))
else:
    print(f'[serve] warn: rem={rem/1048576:.0f}MB (model may exceed detected VRAM={tv:.0f}MB), using conservative defaults',flush=True)
    ub=512
compute_total=ndev*max(nh*ub*ub*4,2*ffn*ub*4)*SAFETY
if pdraft: compute_total+=draft_compute_bytes(nh,ffn,ub,SAFETY)
# Auto ctx fills VRAM (user decision after Run 3, 2026-11-28): the KV cache may
# take what is left of min(97% of VRAM, VRAM - 1 GiB) after the weights, mmproj,
# draft, embeddings sidecar, coexist reserve and the compute estimate, so at
# least FILL_MIN_FREE_MB stays free. The 0.88 headroom in rem above now only
# feeds the ubatch choice. A start that still runs out of memory is retried at
# half the ctx (OOM retry below).
FILL_FRACTION=0.97;FILL_MIN_FREE_MB=1024
def fill_kv_mb(total_mb,fixed_mb,reserve_mb):
    """MiB of VRAM the KV cache may fill: min(FILL_FRACTION of total, total -
    FILL_MIN_FREE_MB) minus the fixed parts and the coexist reserve, never < 0."""
    return max(0.0,min(total_mb*FILL_FRACTION,total_mb-FILL_MIN_FREE_MB)-fixed_mb-reserve_mb)
# Multi-GPU (more than one card): the pooled fill above leaves only ~338 MiB per
# card (3% of 11 GiB) for each CUDA context + driver, which is not enough, and
# llama-server splits layers by --tensor-split so each card must fit on its own.
# So fill per card: min(97% of v_i, v_i - MULTI_GPU_FREE_MB), minus CUDA_CTX_MB
# per card. Provisional values (not measured on a GPU).
MULTI_GPU_FREE_MB=1024;CUDA_CTX_MB=512
def fill_kv_mb_multi(vrams,fixed_mb,reserve_mb):
    """fill_kv_mb for several cards: the per-card fills summed, less CUDA_CTX_MB per card."""
    pool=sum(min(v*FILL_FRACTION,v-MULTI_GPU_FREE_MB) for v in vrams)-len(vrams)*CUDA_CTX_MB
    return max(0.0,pool-fixed_mb-reserve_mb)
# Partial offload (one GPU): GPU_LAYERS unset or 99 means "as many layers as
# fit". When the weights do not fit beside MIN_KV_MB of KV and the compute
# buffers, only a share of the layers goes to the GPU (the rest run on the CPU
# from host RAM) instead of the old warn-and-hope. An explicit other GPU_LAYERS
# is passed as given. Several cards keep --gpu-layers 999 and --tensor-split.
_gl=os.environ.get('GPU_LAYERS','99').strip().lower()
gpu_frac=1.0;gpu_layers_arg=_gl or '99'
if ndev==1 and tv>0 and _gl in ('','99','auto'):
    _n,gpu_frac=offload_plan(nl,wm,pm2+pdraft+pembed+compute_total/1048576+pco,min(tv*FILL_FRACTION,tv-FILL_MIN_FREE_MB),MIN_KV_MB)
    gpu_layers_arg=str(_n)
    if gpu_frac<1.0: print(f'[serve] warn: weights {wm:.0f}MB do not fit {tv:.0f}MB VRAM: partial offload, --gpu-layers {_n} of {nl} (rest on CPU, needs host RAM)',flush=True)
wm_gpu=wm*gpu_frac
if ndev>1: kv_bytes=fill_kv_mb_multi(vrams,wm+pm2+pdraft+pembed+compute_total/1048576,pco)*1048576
else: kv_bytes=fill_kv_mb(tv,wm_gpu+pm2+pdraft+pembed+compute_total/1048576,pco)*1048576
# Measured KV cost per token (models.json kv_mib_per_1k -> KV_MIB_PER_1K): MiB of
# VRAM per 1024 tokens of total ctx, taken from a real ctx sweep, so it carries
# whatever grows with ctx besides the KV cache itself (the MTP draft's cache,
# compute buffers). The planner's own maths undercounts Gemma 4 12B by about
# 2.4x (8.5 vs 20.5 MiB per 1k at Q8_0, Run 3). Only used at the K/V cache type
# it was measured with (KV_CALIB_CACHE); otherwise, and for models without one,
# the GGUF-based maths below applies and the OOM retry is the backstop.
KV_CALIB_CACHE='q8_0'
def kv_calib(ct,ctv,raw):
    """The measured MiB per 1k tokens, or 0 when unset, invalid, or measured at
    another cache type than ct/ctv."""
    raw=(raw or '').strip()
    if not raw: return 0.0
    try: v=float(raw)
    except ValueError: v=-1.0
    if not v>0: print(f'[serve] warn: bad KV_MIB_PER_1K={raw!r}, using the GGUF KV maths',flush=True); return 0.0
    if ct!=KV_CALIB_CACHE or ctv!=KV_CALIB_CACHE:
        print(f'[serve] KV_MIB_PER_1K={v} was measured at {KV_CALIB_CACHE}, cache is {ct}/{ctv}: using the GGUF KV maths',flush=True); return 0.0
    return v
def calib_ctx(kv_bytes,mib_per_1k):
    """Total ctx that kv_bytes holds at the measured cost per 1k tokens."""
    return max(0,int(kv_bytes/1048576/mib_per_1k*1024))
# Without a measured cost the GGUF KV maths undercounts Gemma 4 by ~2.4x (the
# 12B's measured 20.5 vs computed 8.5 MiB per 1k, see models.json notes), and on
# several cards an OOM retry is expensive, so there the planner assumes each
# token costs UNCALIB_KV_FACTOR times more (1 card: unchanged, retry backstops).
UNCALIB_KV_FACTOR=2.4
# 31B Gemma 4 has no measurement. The 2.4x is the 12B's measured/computed ratio;
# what drives it (draft KV, compute buffers growing with ctx) is not in the GGUF
# geometry, so whether it holds for the 31B is UNVERIFIED (docs/known-issues.md,
# "Rentals needed": ctx sweep on a 31B). It is applied to any Gemma 4 without a
# measured cost, on any number of cards: too small a ctx is the safe side, and
# the OOM retry is the backstop either way. KV_FACTOR overrides (1 = off).
def uncalib_factor(arch,ndev,env=None):
    raw=(os.environ.get('KV_FACTOR','') if env is None else env).strip()
    try:
        if raw and float(raw)>0: return float(raw)
    except ValueError: pass
    return UNCALIB_KV_FACTOR if (ndev>1 or str(arch).startswith('gemma4')) else 1.0
kv_mib_1k=kv_calib(ct,ctv,os.environ.get('KV_MIB_PER_1K',''))
if kv_mib_1k: print(f'[serve] KV cost {kv_mib_1k} MiB per 1k ctx (measured, KV_MIB_PER_1K)',flush=True)
# Total context the VRAM budget holds across all slots; how it is split into
# slots is decided further down, once the trained context is known.
ub=int(os.environ.get('UBATCH_SIZE','0')) or ub
# Vision models: non-causal attention requires ubatch >= image token count
if mmp and os.path.isfile(mmp):
    img_max=int(os.environ.get('IMAGE_MAX_TOKENS','2240'))
    ub=max(ub,img_max)
# SWA_FULL=1 passes --swa-full: sliding-window layers then cache the whole ctx.
# The window cells are budgeted for one slot (the unified cache grows them by
# n_swa per extra slot, small next to the 12% headroom).
swa_full=os.environ.get('SWA_FULL','0')=='1'
kv_lay=kv_layout(meta,arch,nl,hd,nk)
kv_bytes_uncal=kv_bytes
def _kv_uncal(kv_mib_1k):
    f=uncalib_factor(arch,ndev)
    if kv_mib_1k or f==1.0: return kv_bytes/max(gpu_frac,0.1),1.0
    return kv_bytes/max(gpu_frac,0.1)/f,f
kv_bytes_uncal,_f=_kv_uncal(kv_mib_1k)
if _f!=1.0: print(f'[serve] no measured KV cost: uncalibrated safety factor {_f} applied to the GGUF KV maths (ctx planned ~{_f}x smaller; UNVERIFIED for this model)',flush=True)
if ct_auto:
    def _ctx_at(t):
        e=EB.get(t,2.0)
        if t==KV_CALIB_CACHE and kv_mib_1k: return calib_ctx(kv_bytes,kv_mib_1k)
        return kv_ctx_budget(kv_bytes/max(gpu_frac,0.1)/uncalib_factor(arch,ndev),kv_lay,e,ub,nl,nkv,nk,hd,swa_full)
    ct=ctv=choose_cache_type(_ctx_at,int(os.environ.get('CACHE_F16_MIN_CTX','65536') or 65536),int(os.environ.get('CACHE_Q8_MIN_CTX','24576') or 24576))
    eb=EB[ct]; kv_mib_1k=kv_mib_1k if ct==KV_CALIB_CACHE else 0.0
    kv_bytes_uncal,_f=_kv_uncal(kv_mib_1k)
    print(f'[serve] cache type auto -> {ct}/{ctv}',flush=True)
ctx_budget=int(os.environ.get('CTX_SIZE','0')) or max(512,((calib_ctx(kv_bytes,kv_mib_1k) if kv_mib_1k else kv_ctx_budget(kv_bytes_uncal,kv_lay,eb,ub,nl,nkv,nk,hd,swa_full))//512)*512)
if not co_ctx_ok(ctx_budget,pco):
    # fail the load so the caller uses the plain variant (swap) instead
    print(f'[serve] ERROR: CO_RESERVE_MB={pco:.0f} leaves ctx {ctx_budget} < {CO_MIN_RP_CTX}; '
          'this pair cannot coexist on this GPU, use the variant without @co',flush=True); sys.exit(1)
# ── context vs. trained context ───────────────────────────────────────────────
# The KV budget above can hand a slot more context than the model was trained
# for; llama-server then either refuses to load or generates gibberish past the
# trained length. CTX_OVERFLOW picks what happens when a slot's share of the
# budget (ctx_budget//slots) exceeds the GGUF's context_length:
#   clamp  — ceiling the context at the trained length (default); the slot
#            slider can't go below the auto slot count
#   yarn   — keep the larger context, extend it with YaRN RoPE scaling
#   linear — planned like clamp: llama-server caps every slot at the trained
#   none     length unless YaRN raises it, so these can't extend anymore
# /app/ctx_overflow (written by the editor) wins over the CTX_OVERFLOW env var,
# the same way /app/cache_type wins over CACHE_TYPE_K/V.
CTX_OVERFLOW_FILE='/app/ctx_overflow'
CTX_OVERFLOW_MODES=('clamp','yarn','linear','none')
co=os.environ.get('CTX_OVERFLOW','').strip().lower()
if os.path.isfile(CTX_OVERFLOW_FILE):
    _v=open(CTX_OVERFLOW_FILE).read().strip().lower()
    if _v: co=_v
if co not in CTX_OVERFLOW_MODES:
    if co: print(f'[serve] warn: unknown CTX_OVERFLOW={co!r}, using clamp',flush=True)
    co='clamp'
# ── slots ─────────────────────────────────────────────────────────────────────
# PARALLEL=auto (what cfginit writes) is one slot of the whole budget under
# yarn; under clamp/linear/none it fills the budget with as many slots as can
# each hold the full trained context. The editor's slot slider stores a
# per-model count in /app/slots/<model id>, which wins over auto and over a
# numeric PARALLEL. cfgedit.py mirrors plan_slots() in JS for the slider, so
# keep the two in step.
MODEL_ID=os.environ.get('MODEL_ID','') or os.path.basename(mp).rsplit('.gguf',1)[0]
SLOTS_DIR='/app/slots';CTX_BUDGET_DIR='/app/ctx_budget'
MAX_SLOTS=_int_setting('MAX_SLOTS',8,1,64)
MIN_SLOT_CTX=2048
# Caps on auto. Run 2b (2026-11-28): auto filled the old KV budget with
# trained-length slots, e.g. Gemma 12B ctx=3,356,672 (8 x 419,584) and Pantheon
# ctx=1,164,288 (4 x 291,072) on an A6000, and both OOMed on compute buffers that
# grow with ctx. Run 3 then measured Gemma 12B at one slot loading fine up to
# ctx 1,703,936, so the flat 131,072 cap is gone: AUTO_CTX_CAP is now only an
# absolute ceiling against absurd values on huge VRAM or a tiny KV cost
# (4,194,304, provisional). Under CTX_OVERFLOW=yarn, auto is one slot taking
# the whole filled budget (F1 option A); under clamp/linear/none AUTO_SLOTS_CAP
# still bounds auto to that many trained-length slots. An explicit CTX_SIZE lifts both; an explicit PARALLEL or
# the slot slider lifts the slot cap and gets the whole filled budget split
# across its slots, which under clamp/linear/none (no extension past the trained
# length) is bounded to slots x trained ctx so the count is honoured. 0 turns a
# cap off. models.json may set them per model.
AUTO_CTX_CAP=_int_setting('AUTO_CTX_CAP',4194304,0,1<<30)
AUTO_SLOTS_CAP=_int_setting('AUTO_SLOTS_CAP',2,0,64)
def auto_budget_cap(budget,train,explicit_ctx,want,ctx_cap,slots_cap,mode='clamp'):
    """(budget, note): the KV budget bounded by the auto caps. Nothing changes
    with an explicit CTX_SIZE. The slot cap only applies to auto outside yarn
    (yarn auto is one slot of the whole budget); an explicit slot count keeps
    the ctx ceiling and, unless mode is yarn, is bounded to want x trained ctx."""
    if explicit_ctx: return budget,''
    cap=budget;why=[]
    if ctx_cap>0 and ctx_cap<cap: cap=ctx_cap;why=[f'AUTO_CTX_CAP={ctx_cap}']
    if not want and mode!='yarn' and slots_cap>0 and train>0 and slots_cap*train<cap:
        cap=slots_cap*train;why=[f'AUTO_SLOTS_CAP={slots_cap} x trained {train}']
    if want and mode!='yarn' and train>0 and want*train<cap:
        cap=want*train;why=[f'{want} slots x trained {train}, {mode} cannot extend']
    if cap>=budget: return budget,''
    return max(512,cap),f'auto capped {budget} -> {max(512,cap)} ({why[0]})'
def model_file(d,mid): return os.path.join(d,''.join(c if c.isalnum() or c in '._-' else '_' for c in mid))
def plan_slots(budget,train,mode,want=0):
    """(slots, per-slot ctx, min, max, auto) for a total budget. Fewer slots
    than auto would push each slot past the trained length, which only yarn
    can do: llama-server caps a slot at the model's n_ctx_train and only
    raises that for YaRN scaling, so linear and none are planned like clamp.
    Those allow auto and up; yarn allows down to 1, and its auto is 1 slot
    taking the whole budget (F1 option A, 2026-11-28)."""
    smax=max(1,min(MAX_SLOTS,budget//MIN_SLOT_CTX))
    sauto=1 if mode=='yarn' else max(1,min(smax,budget//train)) if train>0 else 1
    capped=mode!='yarn' and train>0
    smin=sauto if capped else 1
    n=max(smin,min(smax,want)) if want>0 else sauto
    per=(budget//n//256)*256 or budget//n
    if capped: per=min(per,train)
    return n,per,smin,smax,sauto
want=0;slots_src='auto'
_raw_par=os.environ.get('PARALLEL','auto').strip().lower()
if _raw_par.isdigit() and int(_raw_par)>0: want=int(_raw_par);slots_src='PARALLEL'
try:
    _v=open(model_file(SLOTS_DIR,MODEL_ID)).read().strip()
    if _v.isdigit() and int(_v)>0: want=int(_v);slots_src='slider'
except OSError: pass
n_ctx_train=scalar(P('context_length',0))
ctx_train_known=n_ctx_train>0
ctx_budget_raw=ctx_budget
ctx_budget,cap_note=auto_budget_cap(ctx_budget,n_ctx_train,int(os.environ.get('CTX_SIZE','0') or 0)>0,want,AUTO_CTX_CAP,AUTO_SLOTS_CAP,co)
if cap_note: print(f'[serve] {cap_note}',flush=True)
par,per,slots_min,slots_max,slots_auto=plan_slots(ctx_budget,n_ctx_train,co,want)
if want and par!=want: print(f'[serve] warn: {slots_src} asked for {want} slots, allowed {slots_min}-{slots_max} — using {par}',flush=True)
if slots_src!='auto' and par==slots_auto: slots_src+=' (= auto)'
ctx=per*par
try:
    os.makedirs(CTX_BUDGET_DIR,exist_ok=True)
    open(model_file(CTX_BUDGET_DIR,MODEL_ID)+'.json','w').write(json.dumps(
        {'model_id':MODEL_ID,'ctx_budget':ctx_budget,'n_ctx_train':n_ctx_train if ctx_train_known else 0,
         'max_slots':MAX_SLOTS,'min_slot_ctx':MIN_SLOT_CTX,'ts':int(time.time())}))
except OSError as e: print(f'[serve] warn: could not save ctx budget: {e}',flush=True)
rope_args=[];ctx_note=''
if ctx_train_known and per>n_ctx_train:   # only reachable with yarn
    factor=per/n_ctx_train
    rope_args=['--rope-scaling','yarn','--rope-scale',f'{factor:.4f}','--yarn-orig-ctx',str(n_ctx_train)]
    ctx_note=f'yarn rope scaling x{factor:.2f} past the trained {n_ctx_train}'
elif not vrams and not os.environ.get('CTX_SIZE'):
    ctx_note='no GPU memory detected — set VRAM_MB (or CTX_SIZE) in the container env'
elif ctx_train_known and par==slots_auto and ctx_budget//par>n_ctx_train:
    ctx_note=f'clamped to the trained {n_ctx_train} per slot'+(f' ({co} can\'t extend in llama-server; use yarn)' if co!='clamp' else '')
print(f'[serve] slots: {par} ({slots_src}; auto={slots_auto}, range {slots_min}-{slots_max}) x {per} of budget {ctx_budget}'
      +(f' — {ctx_note}' if ctx_note else ''),flush=True)
if not ctx_train_known:
    n_ctx_train=ctx   # GGUF didn't say; keep reporting something sane
batch=int(os.environ.get('BATCH_SIZE','0')) or batch_cap(ctx,ub,min(vrams) if vrams else None)
if kv_mib_1k: kv_used=kv_mib_1k*ctx/1024*1048576
elif kv_lay and kv_lay[2]>0 and not swa_full: kv_used=kv_lay[0]*eb*ctx+kv_lay[1]*eb*min(ctx,-(-(kv_lay[2]*par+ub)//256)*256)
elif kv_lay: kv_used=sum(kv_lay[:2])*eb*ctx
else: kv_used=2*nkv*nk*hd*eb*ctx
vram_used_mb=int(wm_gpu+pm2+kv_used/1048576+compute_total/1048576)
print(f'[serve] arch={arch} nl={nl} nkv={nkv} nh={nh} nk={nk} hd={hd} ffn={ffn}',flush=True)
print(f'[serve] ctx={ctx} per_slot={ctx//par} batch={batch} ubatch={ub} par={par}',flush=True)
print(f'[serve] weights={wm:.0f}MB mmproj={pm2:.0f}MB draft={pdraft:.0f}MB embed={pembed:.0f}MB kv={kv_used/1048576:.0f}MB compute~{compute_total/1048576:.0f}MB',flush=True)
load_st={'status':'loading','model':os.path.basename(mp),'ctx':ctx,'n_ctx_train':n_ctx_train,'n_ctx_per_slot':ctx//par,'vram_mb':vram_used_mb,'par':par,'port':int(PORT),'ts':int(time.time()),'ctx_overflow':co,'ctx_note':ctx_note,'ctx_train_known':ctx_train_known,'model_id':MODEL_ID,'ctx_budget':ctx_budget,'ctx_budget_raw':ctx_budget_raw,'ctx_cap_note':cap_note,'slots_auto':slots_auto,'slots_min':slots_min,'slots_max':slots_max,'slots_src':slots_src,'oom_retries':0,
         # runner block (guard.py serves these under /props "runner")
         'vram_total_mb':int(tv),'vrams_mb':[int(v) for v in vrams],'gpus':_gpu_names(),
         'cache_type_k':ct,'cache_type_v':ctv,'cache_type_auto':ct_auto,'gpu_layers':('999' if len(vrams)>1 else gpu_layers_arg),'gpu_layers_total':nl,'quant':quant_from_name(os.path.basename(mp)),
         'vision':bool(mmp and os.path.isfile(mmp)),'batch':batch,'ubatch':ub}
write_status(load_st)
args=['--model',mp,'--ctx-size',str(ctx),'--batch-size',str(batch),'--ubatch-size',str(ub),'--parallel',str(par)]
args+=['--host','0.0.0.0','--port',PORT]
args+=['--cache-type-k',ct,'--cache-type-v',ctv]
if swa_full:args+=['--swa-full']
args+=rope_args
if mmp and os.path.isfile(mmp):args+=['--mmproj',mmp]
if os.environ.get('IMAGE_MIN_TOKENS'):args+=['--image-min-tokens',os.environ['IMAGE_MIN_TOKENS']]
if os.environ.get('IMAGE_MAX_TOKENS'):args+=['--image-max-tokens',os.environ['IMAGE_MAX_TOKENS']]
if os.environ.get('MTMD_BATCH_MAX_TOKENS'):args+=['--mtmd-batch-max-tokens',os.environ['MTMD_BATCH_MAX_TOKENS']]
if dmp and os.path.isfile(dmp):
    args+=['--spec-draft-model',dmp]
    if dmp==mp:
        print('[serve] warn: the draft model is the same file as the model — llama.cpp expects the '
              'MTP assistant GGUF as the draft, next to the base model',flush=True)
if os.environ.get('DRAFT_N'):args+=['--spec-draft-n-max',os.environ['DRAFT_N']]
if os.environ.get('MLOCK','0')=='1':args+=['--mlock']
if len(vrams)>1:
    split=','.join(f'{w:.4f}' for w in tensor_split(vrams,(pm2+pdraft+(draft_compute_bytes(nh,ffn,ub,SAFETY)/1048576 if pdraft else 0))))
    args+=['--tensor-split',split,'--gpu-layers','999']
else:
    args+=['--gpu-layers',gpu_layers_arg]
mtp_depth=int(meta.get(f'{arch}.mtp_depth',0) or 0)
mtp_env=os.environ.get('MTP_DRAFT_MAX','')
if mtp_env:
    draft_n=int(mtp_env)
elif mtp_depth>0:
    draft_n=mtp_depth
elif dmp and os.path.isfile(dmp):
    dmeta,darch=pg(dmp)
    draft_n=int(dmeta.get(f'{darch}.mtp_depth',0) or 0)
    if draft_n==0 and 'mtp' in darch.lower():
        d_nl=int(dmeta.get(f'{darch}.block_count',0) or 0)
        draft_n=d_nl if 0<d_nl<=8 else 3
        print(f'[serve] MTP: inferred draft_n={draft_n} from draft model arch={darch!r}',flush=True)
    if draft_n==0 and 'mtp' in os.path.basename(dmp).lower():
        d_nl=int(dmeta.get(f'{darch}.block_count',0) or 0)
        draft_n=d_nl if 0<d_nl<=8 else 3
        print(f'[serve] MTP: inferred draft_n={draft_n} from draft model filename',flush=True)
else:
    draft_n=0
mtp_on=False
if os.environ.get('NO_MTP','0')=='1':
    args+=['--spec-type','none']
    print('[serve] NO_MTP=1: speculative decoding disabled',flush=True)
elif draft_n>0:
    print(f'[serve] MTP: arch={arch} mtp_depth={mtp_depth} draft_n={draft_n}',flush=True)
    args+=['--spec-type','draft-mtp','--spec-draft-n-max',str(draft_n)]
    mtp_on=True
binary=find_binary()

def supports_flag(b,flag):
    """Whether this llama-server build knows a flag, so an older binary never
    gets one it would reject."""
    try:
        h=sp.run([b,'--help'],capture_output=True,text=True,timeout=30)
        return flag in (h.stdout or '')+(h.stderr or '')
    except Exception as e:
        print(f'[serve] warn: could not read {b} --help ({e}), skipping {flag}',flush=True)
        return False

def flash_attn_args(help_text,mode,ctv):
    """Arguments for flash attention. mode FLASH_ATTN: on|off|auto (default:
    on when the V cache is quantised, which llama.cpp only allows with flash
    attention, else auto = pass nothing). Current llama.cpp takes
    `-fa, --flash-attn [on|off|auto]` (a value); older builds had a bare
    `-fa` switch. Which one this binary has is read from its --help.
    UNVERIFIED against the official docs (not reachable when this was written):
    the value form is from llama.cpp's common/arg.cpp as remembered."""
    mode=(mode or 'auto').strip().lower()
    if mode not in ('on','off','auto'): mode='auto'
    if mode=='auto' and ctv not in ('f16','f32','bf16'): mode='on'
    if mode=='auto': return [],'auto'
    if '--flash-attn' not in help_text and '-fa' not in help_text: return [],mode+' (binary has no --flash-attn)'
    valued=any(t in help_text for t in ('[on|off|auto]','on|off|auto'))
    if valued: return ['--flash-attn',mode],mode
    return (['--flash-attn'],mode) if mode=='on' else ([],mode)
def _help_text(b):
    try:
        h=sp.run([b,'--help'],capture_output=True,text=True,timeout=30); return (h.stdout or '')+(h.stderr or '')
    except Exception as e:
        print(f'[serve] warn: could not read {b} --help ({e})',flush=True); return ''
_fa_args,fa_mode=flash_attn_args(_help_text(binary),os.environ.get('FLASH_ATTN',''),ctv)
args+=_fa_args
load_st['flash_attn']=fa_mode
print(f'[serve] flash-attn={fa_mode}',flush=True)

# llama.cpp's automatic memory fitting (--fit, on by default) probes context
# creation before the real load, and some architectures reject that probe
# outright — a Gemma-4 MTP assistant aborts with "Gemma4Assistant requires
# ctx_other to be set". serve.py already picks ctx, batch, ubatch and the GPU
# split itself, so fitting has nothing left to adjust: turn it off whenever MTP
# speculation is on. FIT=on/off overrides, FIT=auto (default) is this rule.
fit=os.environ.get('FIT','auto').strip().lower()
if fit not in ('auto','on','off'):
    print(f'[serve] warn: unknown FIT={fit!r}, using auto',flush=True); fit='auto'
want_fit=fit if fit in ('on','off') else ('off' if mtp_on else '')
if want_fit:
    if supports_flag(binary,'--fit'):
        args+=['--fit',want_fit]
        print(f'[serve] fit={want_fit}'+('' if fit!='auto' else ' (auto: MTP speculation is on)'),flush=True)
    else:
        print(f'[serve] warn: {binary} has no --fit flag, leaving memory fitting as-is',flush=True)
# ── OOM retry (Run 2b) ────────────────────────────────────────────────────────
# The planner's compute estimate does not grow with ctx, so a plan can still
# fail to load. When llama-server dies in startup on a CUDA out-of-memory error,
# serve.py starts it again at half the ctx and half the slots (one slot and
# OOM_MIN_CTX at least), OOM_MAX_ATTEMPTS starts in all, and reports the count
# in serve_status.json (oom_retries). serve.py stays the parent so it can retry:
# it relays llama-server's output to llama-swap's log, forwards SIGTERM/SIGINT/
# SIGHUP, the child dies with it (PR_SET_PDEATHSIG), and it exits with
# llama-server's exit code. OOM_RETRY=0 restores the plain exec.
OOM_PATTERNS=('cudaMalloc failed: out of memory',r'failed to allocate .*compute buffer','failed to create MTP context')
# llama-server's startup-done line (tools/server/server.cpp prints "main: server
# is listening on ..."; the exact wording per build is UNVERIFIED); an OOM after
# it is a runtime failure and is not retried.
READY_PATTERNS=('server is listening','HTTP server listening')
OOM_MAX_ATTEMPTS=3
OOM_MIN_CTX=8192
def oom_shrink(ctx,par,floor=OOM_MIN_CTX):
    """(ctx, par) for the next start after an OOM: both halved, ctx to a multiple
    of 256 and not below floor (or below ctx itself), par not below 1. None when
    nothing is left to shrink."""
    n=max(1,par//2)
    c=max(min(floor,ctx),(ctx//2//256)*256)
    return None if (c,n)==(ctx,par) else (c,n)
def retune_args(args,ctx,par,batch,train,yarn):
    """args with --ctx-size/--parallel/--batch-size replaced and the YaRN flags
    redone for the new per-slot ctx (dropped once a slot fits the trained ctx)."""
    out=[];skip=0
    for a in args:
        if skip: skip-=1; continue
        if a in ('--rope-scaling','--rope-scale','--yarn-orig-ctx'): skip=1; continue
        out.append(a)
    for flag,v in (('--ctx-size',ctx),('--parallel',par),('--batch-size',min(batch,ctx))):
        if flag in out: out[out.index(flag)+1]=str(v)
        else: out+=[flag,str(v)]
    per=ctx//par
    if yarn and train>0 and per>train:
        out+=['--rope-scaling','yarn','--rope-scale',f'{per/train:.4f}','--yarn-orig-ctx',str(train)]
    return out
def _pdeathsig():
    """Child side of Popen: get SIGKILL if serve.py dies, so a killed serve.py
    never leaves a llama-server holding the port and the VRAM."""
    try:
        import ctypes,signal as _sg
        ctypes.CDLL('libc.so.6',use_errno=True).prctl(1,int(_sg.SIGKILL))   # PR_SET_PDEATHSIG
    except Exception: pass
def supervise(binary,args,ctx,par,st,shrink,attempts=OOM_MAX_ATTEMPTS,state=None,signals=True):
    """Run llama-server, retrying a startup OOM via shrink(ctx, par) -> (ctx, par,
    args) or None. Returns the exit code of the last llama-server. `state` (a dict)
    gets the live child and progress for callers and tests."""
    import re as _re,signal as _sg
    state=state if state is not None else {}
    oom_re=_re.compile('|'.join(OOM_PATTERNS));ready_re=_re.compile('|'.join(READY_PATTERNS))
    if signals:
        def _fwd(sig,_frame):
            state['stopping']=True
            ch=state.get('child')
            if ch and ch.poll() is None:
                try: ch.send_signal(sig)
                except OSError: pass
        for _s in (_sg.SIGTERM,_sg.SIGINT,_sg.SIGHUP): _sg.signal(_s,_fwd)
    n=1;retries=0;ctx0,par0=ctx,par
    while True:
        if state.get('stopping'): return 143   # stopped between two attempts
        print(f'[serve] exec {binary} {args}'+(f' (attempt {n}/{attempts})' if n>1 else ''),flush=True)
        write_status(dict(st,ctx=ctx,par=par,n_ctx_per_slot=ctx//par,oom_retries=retries,ts=int(time.time()),cmd=binary+' '+' '.join(args)))
        p=sp.Popen([binary]+args,stdout=sp.PIPE,stderr=sp.STDOUT,text=True,errors='replace',bufsize=1,preexec_fn=_pdeathsig)
        state.update(child=p,attempt=n,ctx=ctx,par=par,ready=False)
        oom=ready=False
        for line in p.stdout:
            sys.stdout.write(line);sys.stdout.flush()
            if not ready and ready_re.search(line):
                ready=True;state['ready']=True
                if retries: write_status(dict(st,ctx=ctx,par=par,n_ctx_per_slot=ctx//par,oom_retries=retries,ts=int(time.time()),cmd=binary+' '+' '.join(args)))
            elif not ready and oom_re.search(line): oom=True
        rc=p.wait();p.stdout.close()
        if not oom or ready or state.get('stopping'): return rc
        nxt=shrink(ctx,par) if n<attempts else None
        if nxt is None:
            msg=(f'llama-server ran out of VRAM (planned ctx={ctx0} par={par0}, last tried ctx={ctx} par={par}) after {n} attempt(s)'
                 +('' if n<attempts else f' (OOM_MAX_ATTEMPTS={attempts})')+'; set a smaller CTX_SIZE/PARALLEL')
            print(f'[serve] ERROR: {msg}',flush=True)
            write_status(dict(st,status='error',error=msg,ctx=ctx,par=par,n_ctx_per_slot=ctx//par,oom_retries=retries,ts=int(time.time())))
            return rc or 1
        c2,p2,args=nxt;n+=1;retries+=1
        print(f'[serve] OOM at ctx={ctx} par={par}; retry {n}/{attempts} at ctx={c2} par={p2}',flush=True)
        ctx,par=c2,p2
for _p in [mp]+([mmp] if mmp and os.path.isfile(mmp) else [])+([dmp] if dmp and os.path.isfile(dmp) else []):
    try: open(_p+'.pid','w').write(str(os.getpid()))
    except: pass
_lib_dir=os.path.dirname(os.path.realpath(binary))
os.environ['LD_LIBRARY_PATH']=_lib_dir+(':'+os.environ['LD_LIBRARY_PATH'] if os.environ.get('LD_LIBRARY_PATH') else '')
if os.environ.get('OOM_RETRY','1').strip()=='0':
    # the old path: hand the process over to llama-server, no retry
    print(f'[serve] exec {binary} {args}',flush=True)
    write_status(dict(load_st,cmd=binary+' '+' '.join(args)))
    os.execv(binary,[binary]+args)
_explicit_batch=int(os.environ.get('BATCH_SIZE','0') or 0)
def _shrink(ctx,par):
    nxt=oom_shrink(ctx,par)
    if nxt is None: return None
    c,n=nxt
    return c,n,retune_args(args,c,n,_explicit_batch or batch_cap(c,ub),n_ctx_train if ctx_train_known else 0,bool(rope_args))
sys.exit(supervise(binary,args,ctx,par,load_st,_shrink))
