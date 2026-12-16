"""Measure pre-encoded gapless stereo MP3s using the recorded source windows."""
import json
from pathlib import Path
import numpy as np
import soundfile as sf
def spectra(x,n=1024):
 z=np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x,n,axis=0)[::n//2]*np.hanning(n).astype('f'),axis=-1)
 return abs(np.concatenate((z,(z[:,0:1]+z[:,1:2])*.707,(z[:,0:1]-z[:,1:2])*.707),axis=1))
def metrics(x,y):
 y=y*np.sqrt(np.mean(x*x)/np.mean(y*y))
 a=spectra(x);b=spectra(y);f=np.fft.rfftfreq(1024,1/44100)
 lg=lambda z:10*np.log10(z+1e-14)
 av=lambda z,m:float(np.mean(z[m])) if m.any() else None
 out={}
 for band,lo,hi in [('low',100,950),('mid',950,5200),('hi',5200,14000),('air',14000,17800)]:
  ix=(f>lo)&(f<=hi)
  p=a[:,:2,ix];q=b[:,:2,ix]
  ep=np.sum(p*p,axis=-1);eq=np.sum(q*q,axis=-1)
  err=np.sum((p-q)**2,axis=-1)
  active=ep>max(1e-5,ep.max()*1e-4)
  out[band]=av(lg(err)-lg(ep),active)
  out[band+'bias']=float(lg(eq.mean())-lg(ep.mean()))
  if band=='mid':
   out['burst']=float(np.percentile((lg(err)-lg(ep))[active],90))
   out['width']=av(abs(lg(np.sum(b[:,3,ix]**2,axis=-1))-lg(np.sum(a[:,3,ix]**2,axis=-1))),np.sum(a[:,3,ix]**2,axis=-1)>ep.max()*.0005)
   # Envelope flutter over ~12 ms on an independent, fixed-width grid.
   p=p[:,:,:96].reshape(-1,2,16,6);q=q[:,:,:96].reshape(-1,2,16,6)
   u=np.sum(p*p,axis=-1);v=np.sum(q*q,axis=-1)
   act=u>max(u.max()*1e-4,1e-5)
   diff=np.clip(lg(v)-lg(u),-24,24)
   out['env']=av(abs(diff),act)
   out['flux']=av(abs(np.diff(diff,axis=0)),act[:-1]&act[1:])
   out['holes']=av((diff<-6)*100.,act)
   out['peaks']=av((diff>6)*100.,act)
   out['shape']=av(np.sum((p-q)**2,axis=-1)/(u+v+1e-14),act)
 return out

if __name__ == '__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('source',type=Path)
 p.add_argument('mp3',type=Path)
 args=p.parse_args()
 m=json.loads(Path(__file__).with_name('meta.json').read_text())[args.source.stem]
 x,s=sf.read(args.source,dtype='float32')
 y,t=sf.read(args.mp3,dtype='float32')
 if s!=44100 or t!=s or x.shape!=y.shape or x.ndim!=2 or x.shape[1]!=2:
  raise ValueError('Expected aligned stereo inputs at 44.1 kHz with equal sample counts')
 a=slice(m['pre'],m['pre']+m['n'])
 print(json.dumps(metrics(x[a],y[a]),indent=2))
