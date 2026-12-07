import argparse,json
from pathlib import Path
import torch
from PIL import Image,ImageDraw
from torchvision.transforms import functional as TF
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2,FasterRCNN_ResNet50_FPN_V2_Weights
from .model import RelationTransformer
from .utils import normalize_label,save_json

@torch.no_grad()
def main():
 p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True); p.add_argument('--image',required=True); p.add_argument('--out',default='outputs/demo')
 p.add_argument('--det-threshold',type=float,default=.55); p.add_argument('--relation-threshold',type=float,default=.15); p.add_argument('--top-k',type=int,default=30); p.add_argument('--max-objects',type=int,default=20); p.add_argument('--batch-size',type=int,default=32)
 a=p.parse_args(); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); ck=torch.load(a.checkpoint,map_location=device,weights_only=False); vocab=ck['vocab']; oi=vocab['objects']; pi=vocab['predicates']; invp={v:k for k,v in pi.items()}
 model=RelationTransformer(ck['num_objects'],ck['num_predicates'],ck['hidden'],ck['heads'],ck['layers'],ck['dropout'],True,ck['model_type']=='transformer',ck.get('ablation','full')!='no_visual',ck.get('ablation','full')!='no_spatial',ck.get('ablation','full')!='no_semantic').to(device); model.load_state_dict(ck['model']); model.eval()
 weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT; detector=fasterrcnn_resnet50_fpn_v2(weights=weights).to(device).eval(); categories=weights.meta['categories']
 im=Image.open(a.image).convert('RGB'); w,h=im.size; pred=detector([TF.to_tensor(im).to(device)])[0]
 boxes=pred['boxes'].cpu().tolist(); labels=pred['labels'].cpu().tolist(); scores=pred['scores'].cpu().tolist(); objects=[]
 for box,label,score in zip(boxes,labels,scores):
  name=normalize_label(categories[label]); oid=oi.get(name,0)
  if score<a.det_threshold or oid==0: continue
  x1,y1,x2,y2=box; objects.append({'name':name,'class_id':oid,'bbox':[x1,y1,x2-x1,y2-y1],'score':float(score)})
 objects=objects[:a.max_objects]; print(f'Detector: {len(objects)} retained objects with labels in VG vocabulary')
 if len(objects)<2: raise RuntimeError('Need at least two detector objects whose labels exist in the Visual Genome object vocabulary. Try lowering --det-threshold or inspect detector/VG label overlap.')
 tf=lambda crop: TF.normalize(TF.resize(TF.to_tensor(crop),[224,224]),[.485,.456,.406],[.229,.224,.225])
 samples=[]
 for i,s in enumerate(objects):
  for j,o in enumerate(objects):
   if i==j: continue
   sb=s['bbox']; ob=o['bbox']
   def getcrop(b):
    x,y,bw,bh=b; return tf(im.crop((max(0,int(x)),max(0,int(y)),min(w,max(1,int(x+bw))),min(h,max(1,int(y+bh))))))
   ux=min(sb[0],ob[0]); uy=min(sb[1],ob[1]); ur=max(sb[0]+sb[2],ob[0]+ob[2]); ub=max(sb[1]+sb[3],ob[1]+ob[3])
   vis=torch.stack([getcrop(sb),getcrop(ob),getcrop([ux,uy,ur-ux,ub-uy])])
   def norm(b): return [b[0]/w,b[1]/h,b[2]/w,b[3]/h,(b[0]+b[2]/2)/w,(b[1]+b[3]/2)/h]
   x=norm(sb); y=norm(ob); ix=max(0,min(sb[0]+sb[2],ob[0]+ob[2])-max(sb[0],ob[0])); iy=max(0,min(sb[1]+sb[3],ob[1]+ob[3])-max(sb[1],ob[1])); inter=ix*iy; aa=sb[2]*sb[3]; bb=ob[2]*ob[3]
   spatial=torch.tensor(x[:4]+y[:4]+[y[4]-x[4],y[5]-x[5],aa/max(1,bb),inter/max(1,aa+bb-inter)],dtype=torch.float32)
   samples.append((vis,spatial,s['class_id'],o['class_id'],i,j))
 all_preds=[]
 for start in range(0,len(samples),a.batch_size):
  part=samples[start:start+a.batch_size]; v=torch.stack([x[0] for x in part]).to(device); sp=torch.stack([x[1] for x in part]).to(device); su=torch.tensor([x[2] for x in part],device=device); ob=torch.tensor([x[3] for x in part],device=device)
  probs=torch.softmax(model(v,sp,su,ob),dim=1).cpu()
  for row,item in zip(probs,part):
   for pid,score in enumerate(row.tolist()):
    if pid==0 or score<a.relation_threshold: continue
    all_preds.append({'subject_index':item[4],'object_index':item[5],'predicate':invp.get(pid,'unknown'),'predicate_id':pid,'score':float(score)})
 all_preds.sort(key=lambda x:x['score'],reverse=True); edges=all_preds[:a.top_k]
 graph={'image':str(a.image),'objects':objects,'relationships':edges,'note':'Predicted graph. Detector labels are restricted to classes present in the Visual Genome training vocabulary.'}
 out=Path(a.out); out.mkdir(parents=True,exist_ok=True); save_json(graph,out/'scene_graph.json')
 # Simple visual overlay with boxes and numbered relation list.
 canvas=im.copy(); draw=ImageDraw.Draw(canvas)
 for idx,obj in enumerate(objects):
  x,y,bw,bh=obj['bbox']; draw.rectangle((x,y,x+bw,y+bh),outline='lime',width=3); draw.text((x,max(0,y-15)),f"{idx}:{obj['name']} {obj['score']:.2f}",fill='yellow',stroke_width=2,stroke_fill='black')
 lines=[]
 for e in edges[:15]:
  s=objects[e['subject_index']]; o=objects[e['object_index']]; lines.append(f"{s['name']} --{e['predicate']}--> {o['name']} ({e['score']:.2f})")
 canvas.save(out/'scene_graph_boxes.jpg')
 (out/'triples.txt').write_text('\n'.join(lines),encoding='utf8')
 print('Saved:',out/'scene_graph.json'); print('\n'.join(lines[:15]))
if __name__=='__main__': main()
