from __future__ import annotations
import argparse, json, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, classification_report
from model import build_model
from data import load_imagefolder


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def evaluate(model, loader, device):
    model.eval(); ys=[]; preds=[]; total_loss=0.0
    criterion=nn.CrossEntropyLoss()
    with torch.no_grad():
        for x,y in loader:
            x,y=x.to(device),y.to(device)
            logits=model(x); total_loss += criterion(logits,y).item()*len(y)
            preds.extend(logits.argmax(1).cpu().tolist()); ys.extend(y.cpu().tolist())
    return {"loss": total_loss/max(1,len(ys)), "accuracy": accuracy_score(ys,preds),
            "macro_f1": f1_score(ys,preds,average='macro',zero_division=0),
            "report": classification_report(ys,preds,zero_division=0,output_dict=True)}, ys, preds


def main():
    p=argparse.ArgumentParser(description='Train MobileNetV3-Small on an ImageFolder dataset.')
    p.add_argument('--data',required=True,help='Folder containing one subfolder per class.')
    p.add_argument('--epochs',type=int,default=10); p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--lr',type=float,default=1e-3); p.add_argument('--image-size',type=int,default=224)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--output',default='models/skin_mobilenetv3.pth')
    args=p.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not (0 < args.lr < 1): p.error('epochs/batch-size must be positive and lr must be between 0 and 1')
    seed_everything(args.seed); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_ds,val_ds,classes=load_imagefolder(args.data,args.image_size,seed=args.seed)
    train_loader=DataLoader(train_ds,batch_size=args.batch_size,shuffle=True,num_workers=0)
    val_loader=DataLoader(val_ds,batch_size=args.batch_size,shuffle=False,num_workers=0)
    model=build_model(len(classes)).to(device); criterion=nn.CrossEntropyLoss()
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr)
    best_f1=-1; history=[]; start=time.time()
    for epoch in range(1,args.epochs+1):
        model.train(); running=0.0
        for x,y in train_loader:
            x,y=x.to(device),y.to(device); optimizer.zero_grad(set_to_none=True)
            loss=criterion(model(x),y); loss.backward(); optimizer.step(); running += loss.item()*len(y)
        metrics,_,_=evaluate(model,val_loader,device)
        row={"epoch":epoch,"train_loss":running/max(1,len(train_ds)),"val_loss":metrics['loss'],"val_accuracy":metrics['accuracy'],"val_macro_f1":metrics['macro_f1']}
        history.append(row); print(json.dumps(row))
        if metrics['macro_f1']>best_f1:
            best_f1=metrics['macro_f1']; Path(args.output).parent.mkdir(parents=True,exist_ok=True)
            torch.save({"model_state_dict":model.cpu().state_dict(),"classes":classes,"image_size":args.image_size,
                        "normalization":{"mean":[0.485,0.456,0.406],"std":[0.229,0.224,0.225]},
                        "validation_metrics":metrics,"seed":args.seed},args.output)
            model.to(device)
    Path(args.output).with_suffix('.history.json').write_text(json.dumps({"history":history,"elapsed_seconds":time.time()-start},indent=2))
    print(f"Saved best checkpoint: {args.output}")
    print('NOTE: random image-level split is for a quick baseline only. For research results, create patient-level splits before training.')

if __name__=='__main__': main()
