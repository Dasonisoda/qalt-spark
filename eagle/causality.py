"""Test the actual checkpoint with adversarial replacements of future rows."""
from evaluate import predict
from model import Frozen,restore
from extract import HERE,row
import torch
import numpy as np

@torch.inference_mode()
def main():
    f=Frozen()
    net=restore(HERE/'eagle_v1.bin',f)
    embedding=f.unpack(f.emb.cuda())
    prompts=np.fromfile(HERE/'prompts.bin',row)
    held=np.fromfile(HERE/'eval_unseen.bin',row)
    short=torch.from_numpy(np.fromfile(HERE/'shortlist.i32','<i4')).cuda()
    for i,name in enumerate(('ko','code','math')):
        p=prompts[prompts['seq']==i]
        d=held[held['seq']==i].copy()
        # Change the hidden at the boundary and every later input. Row j's
        # hidden is available only for draft starts strictly after j.
        j=len(d)//2
        d['h'][j:]=0
        d['token'][j+1:]=63
        d['target'][j:]=127
        d['next'][j:]=127
        d['top']['score'][j:]=0
        d['top']['id'][j:]=0
        pred,prob=predict(net,f,embedding,p,d,short)
        original=np.load(HERE/f'short_{name}.npz')
        assert np.array_equal(pred[:j+1],original['ids'][:j+1])
        assert np.array_equal(prob[:j+1],original['probs'][:j+1])
        assert (pred[j+1:]!=original['ids'][j+1:]).any()
        print(name,j+1,'starts × six draft steps unchanged, replaced suffix changed')
if __name__=='__main__':main()
