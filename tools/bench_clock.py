"""Match acoustic transients to Arduino relay event times across candidate Teleplot logs."""
from pathlib import Path
import re
import subprocess
import numpy as np
from scipy import signal, ndimage


def relay_times(path):
    events = re.findall(rb'# Relay 1 (?:ON|OFF)[^\x00]{0,80}?ms=(\d+)', path.read_bytes())
    return np.array([int(t)/1000 for t in events])


def bench_samples(path):
    data = path.read_bytes()
    flow = list(re.finditer(rb'# FLOW ms=(\d+)[^\x00]*?flow_sccm=(-?[\d.]+) status=(\w+) relay=\w+ fault_latched=(\w+)',data))
    if not flow:
        raise ValueError(f"No controller clock references in {path.name}")
    positions = np.array([m.start() for m in flow])
    flow_times = np.array([int(m[1]) for m in flow])
    samples = []
    for m in re.finditer(rb'(\d{4,10}),[\d.]+,[\d.]+,(-?[\d.]+),OK\x00',data):
        # The binary prefix sometimes ends in an ASCII digit. Resolve its length
        # against the neighboring controller clock, rather than a fixed digit count.
        j = np.searchsorted(positions,m.start())
        j = min(range(max(0,j-1),min(len(flow),j+1)),key=lambda k:abs(positions[k]-m.start()))
        digits = m[1]
        ms = min((int(digits[k:]) for k in range(len(digits)-2)),key=lambda n:abs(n-flow_times[j]))
        if abs(ms-flow_times[j])<1800:
            samples.append((ms/1000,float(m[2])))
    pressure = np.array(samples)
    if len(pressure)<2 or np.any(np.diff(pressure[:,0])<=0) or np.any(np.diff(flow_times)<=0):
        raise ValueError(f"Unordered sensor records in {path.name}")
    return pressure, [(int(m[1])/1000,float(m[2]),m[3].decode(),m[4].decode()) for m in flow]


def pyav_wave(video):
    import av
    with av.open(str(video)) as c:
        resampler = av.AudioResampler(format="s16",layout="mono",rate=16000)
        chunks = []
        def append(frames):
            for f in frames:
                if f.pts is None:
                    raise ValueError("Missing audio timestamps")
                start = round(float(f.pts*f.time_base)*16000)
                chunks.append((start,f.to_ndarray().reshape(-1).astype(float)/32768))
        for frame in c.decode(audio=0):
            append(resampler.resample(frame))
        append(resampler.resample(None))
    if not chunks:
        raise ValueError("Empty audio")
    wave = np.zeros(max(start+len(a) for start,a in chunks))
    for start,a in chunks:
        wave[max(0,start):start+len(a)] = a[max(0,-start):]
    return wave

def wsl_wave(video, helper):
    import struct
    def linux_path(path):
        path=Path(path).resolve()
        return '/mnt/'+path.drive[0].lower()+'/'+path.as_posix()[3:]
    data=subprocess.run(['wsl.exe','--exec',linux_path(helper),linux_path(video)],capture_output=True,check=True).stdout
    chunks=[]
    pos=0
    while pos<len(data):
        t,rate,count=struct.unpack_from('<dII',data,pos)
        pos+=16
        if not (4000<=rate<=192000 and 0<count<65536):raise ValueError("Invalid native audio frame")
        samples=np.frombuffer(data,dtype='<f4',count=count,offset=pos)
        chunks.append((round(t*rate),samples,rate))
        pos+=count*4
    if not chunks or len({r for _,_,r in chunks})!=1:raise ValueError("Unsupported audio")
    rate=chunks[0][2]
    pcm=np.zeros(max(i+len(a) for i,a,_ in chunks))
    for i,a,_ in chunks:
        pcm[max(0,i):i+len(a)]=a[max(0,-i):]
    divisor=np.gcd(rate,16000)
    return signal.resample_poly(pcm,16000//divisor,rate//divisor)


def clicks(video):
    import os
    helper=os.environ.get('ACTUATOR_AUDIO_HELPER')
    wave=wsl_wave(video,helper) if helper else pyav_wave(video)
    f,t,z = signal.stft(wave,16000,nperseg=160,noverlap=120)
    power = np.mean(abs(z[(f>=1800)&(f<=7300)])**2,axis=0)
    db = 10*np.log10(power+1e-14)
    excess = db-ndimage.median_filter(db,size=61)
    idx = signal.find_peaks(excess,distance=44,prominence=8,height=8)[0]
    return t[idx], excess[idx], len(wave)/16000


def align(events, peaks, strength, duration):
    if len(events)<6 or len(peaks)<6:
        return None
    # Vote for a clock offset independently for each event/peak pair.
    shifts = (events[:,None]-peaks).ravel()
    bins = np.round(shifts/.04).astype(int)
    counts = np.bincount(bins-bins.min(),weights=np.tile(np.clip(strength,0,35),len(events)))
    votes = np.convolve(counts,np.ones(3),'same')
    candidate_bins = signal.find_peaks(votes,distance=8)[0]
    trials = []
    for bi in sorted(candidate_bins,key=lambda i:votes[i],reverse=True)[:50]:
        offset = (bi+bins.min())*.04
        slope = 1.
        for tol in (.115,.065,.045):
            predicted = (events-offset)/slope
            idx = np.abs(predicted[:,None]-peaks).argmin(axis=1)
            use = abs(predicted-peaks[idx])<tol
            if use.sum()<5:break
            slope, offset = np.polyfit(peaks[idx[use]],events[use],1)
        if use.sum()<5 or abs(slope-1)>.004:continue
        observed=peaks[idx[use]]
        errors=events[use]-(slope*observed+offset)
        in_clip = ((events>=offset)&(events<=offset+duration*slope)).sum()
        score = use.sum() + np.clip(strength[idx[use]],0,40).sum()/100 - .35*(in_clip-use.sum())
        trials.append(dict(score=float(score),n=int(use.sum()),expected=int(in_clip),offset=float(offset),
                           slope=float(slope),max_residual=float(max(abs(errors))),span=float(np.ptp(observed)),
                           events=events[use].tolist(), audio=observed.tolist()))
    return max(trials,key=lambda r:r['score']) if trials else None
