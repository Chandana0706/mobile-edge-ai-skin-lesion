"""Optional PyTorch -> TensorFlow Lite conversion using ai-edge-torch.
Install the optional converter in a compatible environment: pip install ai-edge-torch.
"""
import argparse, torch
from src.model import load_checkpoint

def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',default='models/skin_mobilenetv3.pth'); p.add_argument('--output',default='models/skin_mobilenetv3.tflite'); args=p.parse_args()
    try: import ai_edge_torch
    except ImportError as e: raise SystemExit('Missing optional dependency. Install with: pip install ai-edge-torch') from e
    device=torch.device('cpu'); model,classes,ckpt=load_checkpoint(args.checkpoint,device)
    sample=torch.randn(1,3,ckpt.get('image_size',224))
    converted=ai_edge_torch.convert(model.eval(),(sample,))
    converted.export(args.output)
    print(f'Exported TFLite model for classes: {classes} -> {args.output}')

if __name__=='__main__': main()
