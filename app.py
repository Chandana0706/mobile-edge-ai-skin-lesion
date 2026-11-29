from pathlib import Path
import torch
import gradio as gr
from PIL import Image
from src.model import load_checkpoint
from src.quality import assess_image

CHECKPOINT=Path('models/skin_mobilenetv3.pth')
DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODEL=CLASSES=None
if CHECKPOINT.exists():
    try: MODEL,CLASSES,_=load_checkpoint(str(CHECKPOINT),DEVICE)
    except Exception as exc: print(f'Could not load checkpoint: {exc}')

MEAN=torch.tensor([0.485,0.456,0.406]).view(1,3,1,1)
STD=torch.tensor([0.229,0.224,0.225]).view(1,3,1,1)

def predict(image):
    if image is None: return 'Please upload an image.', 'No image quality assessment.'
    if not isinstance(image,Image.Image): image=Image.fromarray(image)
    q=assess_image(image)
    quality=f"Brightness: {q['brightness']} | Sharpness indicator: {q['edge_variance']}\n" + ('\n'.join('• '+x for x in q['issues']) if q['issues'] else 'No obvious basic quality issue detected.')
    if MODEL is None:
        return ('**Model not trained yet.**\n\nUpload a labelled research dataset and run the training command in README.md. This demo will not invent a prediction.',quality)
    import torchvision.transforms as T
    x=T.Compose([T.Resize((224,224)),T.ToTensor()])(image.convert('RGB')).unsqueeze(0)
    x=(x-MEAN)/STD
    with torch.no_grad(): probs=torch.softmax(MODEL(x.to(DEVICE)),dim=1)[0].cpu().numpy()
    ranking=sorted(zip(CLASSES,probs),key=lambda z:z[1],reverse=True)[:3]
    result='**Research-model output (not a diagnosis):**\n\n'+'\n'.join(f'- {name}: {score:.1%}' for name,score in ranking)
    result+='\n\nA low score cannot rule out skin cancer. A changing, bleeding, painful or persistent lesion should be assessed by a qualified clinician.'
    return result,quality

with gr.Blocks(title='Mobile Edge AI Skin-Lesion Research Prototype') as demo:
    gr.Markdown('# Mobile Edge AI for Skin-Lesion Classification\nResearch prototype • local inference when a trained checkpoint is available • not for diagnosis')
    with gr.Row():
        inp=gr.Image(type='pil',label='Upload lesion image')
        with gr.Column():
            out=gr.Markdown(label='Model output')
            quality=gr.Textbox(label='Image quality checks',lines=5)
    btn=gr.Button('Analyse image')
    btn.click(predict,inputs=inp,outputs=[out,quality])
    gr.Markdown('**Safety:** This tool is not a medical device. Do not use it to self-diagnose or delay professional care.')

if __name__=='__main__': demo.launch(server_name='127.0.0.1',server_port=7860,share=False)
