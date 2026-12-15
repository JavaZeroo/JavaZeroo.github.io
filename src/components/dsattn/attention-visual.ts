/** Static tensor illustrations. Cells show axes/structure, not measured activations. */
export type Tone = 'q' | 'kv' | 'value' | 'index' | 'cache' | 'neutral';
type Tag = 'rect' | 'path' | 'circle' | 'text' | 'line' | 'polygon';
export interface Mark { tag: Tag; attrs: Record<string,string|number>; text?: string }
interface TensorOptions { rows?: number; cols?: number; selected?: number[]; split?: number; rowTones?: Tone[] }
class Drawing {
  marks: Mark[]=[];
  notes: string[]=[];
  constructor(public id:string, public title:string, public subtitle:string, public width:number, public height:number, public caption:string) {}
  add(tag:Tag,attrs:Mark['attrs'],text?:string){this.marks.push({tag,attrs,text});}
  text(text:string,x:number,y:number,size=14,tone:Tone='neutral',anchor='middle',weight=400){
    this.add('text',{x,y,'font-size':size,'text-anchor':anchor,'font-weight':weight,class:`tensor-label ${tone}`},text);
  }
  rect(x:number,y:number,w:number,h:number,tone:Tone='neutral',style='cell',opacity=1){
    this.add('rect',{x,y,width:w,height:h,rx:style==='cell'?3:9,class:`${style} ${tone}`,'fill-opacity':opacity});
  }
  path(d:string,tone:Tone='neutral',arrow=true,style='flow'){
    this.add('path',{d,class:`${style} ${tone}`,...(arrow?{'marker-end':`url(#attn-${this.id}-${tone})`}:{})});
  }
  circle(x:number,y:number,r:number,tone:Tone='neutral',style='operator'){
    this.add('circle',{cx:x,cy:y,r,class:`${style} ${tone}`});
  }
  panel(x:number,y:number,w:number,h:number,title:string,tone:Tone='neutral'){
    this.rect(x,y,w,h,tone,'panel');this.text(title,x+18,y+27,16,tone,'start',650);
  }
  tensor(x:number,y:number,w:number,h:number,title:string,shape:string,tone:Tone='kv',o:TensorOptions={}){
    const rows=o.rows??1,cols=o.cols??6,gap=4,cw=(w-(cols-1)*gap)/cols,ch=(h-(rows-1)*gap)/rows;
    this.text(title,x+w/2,y-32,15,tone,'middle',600);
    this.text(shape,x+w/2,y-12,12.5,'neutral');
    for(let r=0;r<rows;r++)for(let c=0;c<cols;c++){
      const color=o.rowTones?.[r]??(o.split&&c>=Math.round(cols*o.split)?'index':tone);
      const active=!o.selected||o.selected.includes(r);
      this.rect(x+c*(cw+gap),y+r*(ch+gap),cw,ch,color,active?'cell':'muted-cell',active?0.5+((r*3+c*5)%7)/14:0.45);
    }
    return {x,y,w,h,cx:x+w/2,cy:y+h/2,right:x+w,bottom:y+h};
  }
  projection(x:number,y:number,w:number,title:string,shape:string,tone:Tone='q'){
    this.text(title,x+w/2,y-16,14,tone,'middle',600);
    this.add('polygon',{points:`${x},${y+10} ${x+w},${y+26} ${x+w},${y+64} ${x},${y+80}`,class:`projection ${tone}`});
    for(let r=0;r<3;r++)for(let c=0;c<4;c++)this.rect(x+w*.31+c*11,y+28+r*11,8,8,tone,'cell');
    this.text(shape,x+w/2,y+103,12.5,'neutral');
  }
  norm(x:number,y:number,w:number,dim:string){
    this.text('RMSNorm',x+w/2,y-16,14,'q','middle',600);
    const before=[.3,.9,.55],after=[.5,.7,.6];
    for(let i=0;i<3;i++){
      this.rect(x+i*13,y+60-before[i]*45,9,before[i]*45,'q','solid',.45);
      this.rect(x+w-38+i*13,y+60-after[i]*45,9,after[i]*45,'q','solid');
    }
    this.path(`M${x+46} ${y+40}H${x+w-46}`,'q');
    this.text(`${dim} 维保持不变`,x+w/2,y+100,12.5);
  }
  rope(x:number,y:number,size=70,reverse=false,caption=true){
    const cx=x+size/2,cy=y+size/2,r=size*.34;
    this.circle(cx,cy,r,'index','orbit');
    this.path(`M${cx} ${cy}h${r}`,'neutral',false,'detail');
    const dx=reverse?r*.8:r*.45,dy=reverse?-r*.6:-r*.89;
    this.path(`M${cx} ${cy}l${dx} ${dy}`,'index',true,'detail');
    this.path(`M${cx+r} ${cy}A${r} ${r} 0 0 0 ${cx+dx} ${cy+dy}`,'index',true,'detail');
    this.text(reverse?'反向 RoPE':'RoPE',cx,y-9,14,'index','middle',600);
    if(caption)this.text(reverse?'转回当前坐标':'按位置旋转',cx,y+size+18,12.5);
  }
  op(x:number,y:number,label:string,tone:Tone='q',r=22){
    this.circle(x,y,r,tone);this.text(label,x,y+6,20,tone,'middle',600);
  }
  scores(x:number,y:number,w:number,title:string,shape:string,tone:Tone='q',selected?:number[]){
    this.text(title,x+w/2,y-32,15,tone,'middle',600);this.text(shape,x+w/2,y-12,12.5);
    const values=selected?[.25,.82,.42,.58,.18,.94,.34,.62]:[.25,.82,.42,.58],cw=(w-(values.length-1)*4)/values.length;
    values.forEach((v,i)=>this.rect(x+i*(cw+4),y+55-v*55,cw,v*55,tone,selected&&!selected.includes(i)?'muted-cell':'solid',.8));
    this.path(`M${x} ${y+57}H${x+w}`,'neutral',false,'axis');
    return {bottom:y+57};
  }
  weights(x:number,y:number,w:number,title='注意力权重',shape='N 个位置 · 权重合计为 1',sink=false){
    this.text(title,x+w/2,y-32,15,'value','middle',600);this.text(shape,x+w/2,y-12,12.5);
    const values=sink?[.16,.28,.19,.22,.15]:[.188,.333,.223,.256];let offset=x;
    values.forEach((v,i)=>{const width=v*(w-(values.length-1)*3);this.rect(offset,y,width,38,sink&&i===values.length-1?'neutral':'value',sink&&i===values.length-1?'sink':'solid',.45+i*.06);offset+=width+3;});
    if(sink)this.text('灰色部分：sink',x+w,y+62,12.5,'neutral','end');
  }
  weighted(x:number,y:number,w:number,rowsLabel:string,features:string,title='按权重汇总 Value'){
    this.text(title,x+w/2,y-32,15,'value','middle',600);
    const gx=x+78,gw=w-88,rows=4,cols=6,gap=5,cw=(gw-(cols-1)*gap)/cols,ch=18;
    const weight=[.565,1,.67,.769];
    this.text('权重',x+30,y-10,12.5);this.text(`${rowsLabel} 条 × ${features} 特征`,gx+gw/2,y-10,12.5);
    for(let r=0;r<rows;r++){
      this.rect(x+8,y+r*28,45*weight[r],18,'value','solid');
      this.text('×',x+61,y+r*28+14,14,'value');
      for(let c=0;c<cols;c++)this.rect(gx+c*(cw+gap),y+r*28,cw,ch,'value','cell',weight[r]);
    }
    for(let c=0;c<cols;c++){
      const cx=gx+c*(cw+gap)+cw/2;
      this.path(`M${cx} ${y+108}V${y+143}`,'value',true,'detail');
      this.rect(gx+c*(cw+gap),y+151,cw,24,'value','cell');
    }
    this.text('按列相加',x+32,y+134,12.5,'value');
    this.text(`输出仍为 ${features} 维`,gx+gw/2,y+201,13,'value');
  }
  dotPairs(x:number,y:number,w:number,dim:string,tone:Tone,qLabel:string,kLabel:string){
    const cols=dim==='64'?3:6,step=w/6,start=x+(w-cols*step)/2,centers=Array.from({length:cols},(_,i)=>start+step*(i+.5));
    this.text(qLabel.split(' · ')[0],x+w/2-12,y-16,14,'q','end',600);
    this.text(kLabel.split(' · ')[0],x+w/2+12,y-16,14,tone,'start',600);
    for(const c of centers){
      this.rect(c-25,y,22,28,'q','cell');
      this.rect(c+3,y+80,22,28,tone,'cell');
      this.path(`M${c-14} ${y+28}V${y+124}L${c-7} ${y+142}`,'q',false,'detail');
      this.path(`M${c+14} ${y+108}V${y+124}L${c+7} ${y+142}`,tone,false,'detail');
      this.op(c,y+155,'×',tone,13);
      this.path(`M${c} ${y+169}V${y+187}`,tone,true,'detail');
      this.rect(c-11,y+192,22,23,tone,'solid',.65);
      this.path(`M${c} ${y+215}V${y+240}`,tone,false,'detail');
    }
    this.path(`M${centers[0]} ${y+240}H${centers.at(-1)}`,tone,false,'detail');
    this.path(`M${x+w/2} ${y+240}V${y+257}`,tone,true,'detail');
    this.op(x+w/2,y+281,'+',tone,20);
    this.text(`合并 ${dim} 个乘积`,x+w/2-34,y+286,12.5,tone,'end');
    this.path(`M${x+w/2} ${y+301}V${y+345}`,tone);
    this.rect(x+w/2-22,y+350,44,30,tone,'solid',.75);
    return {x:x+w/2,y:y+380};
  }
  pool(x:number,y:number,w:number,span:number){
    const a=x+10,b=x+w/2+25,tw=w/2-45;
    this.tensor(a,y,tw,88,'内容投影',`${span} 条 × 512 特征`,'kv',{rows:Math.min(span,4),cols:6});
    this.tensor(b,y,tw,88,'门控权重',`${span} 条 × 512 · 按列 softmax`,'index',{rows:Math.min(span,4),cols:6});
    this.path(`M${a+tw/2} ${y+88}V${y+117}H${x+w/2-25}`,'kv');
    this.path(`M${b+tw/2} ${y+88}V${y+117}H${x+w/2+25}`,'index');
    this.op(x+w/2,y+117,'×','kv',19);
    this.text('对应格子相乘',x+w/2+34,y+149,12.5,'kv','start');
    const gx=x+30,gw=w-60,cw=(gw-25)/6;
    const count=Math.min(span,4),rh=(86-(count-1)*6)/count;
    for(let r=0;r<count;r++)for(let c=0;c<6;c++)this.rect(gx+c*(cw+5),y+178+r*(rh+6),cw,rh,'kv','cell',.25+((c*3+r*5)%8)/11);
    this.path(`M${x+w/2} ${y+136}V${y+171}`,'kv');
    for(let c=0;c<6;c++){
      const cx=gx+c*(cw+5)+cw/2;
      this.path(`M${cx} ${y+267}V${y+299}`,'kv',true,'detail');
      this.rect(gx+c*(cw+5),y+307,cw,26,'kv','cell');
    }
    this.text('沿 token 方向逐列相加',x+w/2,y+364,13,'kv');
    this.text('1 条压缩结果 · 仍有 512 个特征',x+w/2,y+386,13,'kv');
  }
}

function classic(grouped:boolean){
  const g=new Drawing(grouped?'gqa':'mha',grouped?'GQA · 8 个 query 头，共读一组 KV':'MHA · 每个 query 头，都有自己的 KV',
    grouped?'V1-67B：64 个 query 头分成 8 组。下面先放大其中 1 组，再看 1 个头怎样计算。':'V1-7B：32 个 query 头。每个头用自己的 Key 打分，用自己的 Value 生成输出。',1100,1160,
    grouped?'8 个头共享 K、V 的来源，但各自的分数和注意力权重仍独立。缓存只有 8 组，临时的头匹配不增加持久缓存。':'每个头独立完成点积、softmax 与 Value 汇总，最后合并全部头并投影回隐藏维度。');
  g.panel(25,108,1050,345,grouped?'同一组内：共用缓存，各自算注意力':'逐头对应：每个头各有一份缓存');
  const count=grouped?8:3;
  for(let i=0;i<count;i++){
    const y=grouped?171+i*31:188+i*91;
    const label=grouped?`Q${i}`:i===2?'Q31':'Q'+i;
    g.text(label,68,y+14,13,'q');
    for(let c=0;c<5;c++)g.rect(110+c*26,y,22,20,'q','cell');
    g.path(`M240 ${y+10}H340`,'q');g.op(365,y+10,'·','q',14);
    if(grouped){g.path(`M565 ${y+10}H382`,'kv');}
    else {
      for(let c=0;c<5;c++)g.rect(445+c*22,y-8,18,36,'kv','cell');
      g.path(`M440 ${y+10}H384`,'kv');g.text(i===2?'K31':'K'+i,610,y+14,13,'kv');
      for(let c=0;c<5;c++)g.rect(710+c*22,y-8,18,36,'value','cell');
      g.text(i===2?'V31':'V'+i,860,y+14,13,'value');
    }
  }
  if(grouped){
    g.tensor(650,202,150,148,'共享 Key','N 条 × 128 维','kv',{rows:5,cols:5});
    g.tensor(870,202,150,148,'共享 Value','N 条 × 128 维','value',{rows:5,cols:5});
    g.path('M650 276H565V181','kv',false);g.path('M565 276V398','kv',false);
    g.text('其余 7 组同样组织',835,405,13);
  }else{g.text('每份 K / V：N 条历史 × 128 特征；中间的头省略',700,420,13);}
  g.text('放大任意 1 个头',40,500,17,'neutral','start',650);
  g.tensor(50,570,200,36,'当前 Query','128 维','q');
  g.tensor(340,570,210,110,'这个头对应的 Key','N 条 × 128 特征','kv',{rows:4});
  g.op(650,625,'·','q',24);g.path('M250 588H285V520H650V595','q');g.path('M550 625H622','kv');
  g.text('逐行点积，再缩放',650,682,13,'q');
  g.scores(785,586,250,'每条历史得到 1 个分数','N 个 score');g.path('M676 625H775','q');
  g.panel(25,735,1050,335,'同一个头：沿历史位置分配权重，再保留 Value 的特征');
  g.weights(65,830,270,'softmax 后的权重','同一组 N 个位置');
  g.path('M910 645V710H1035V818H780Q770 806 760 818H365V849H341','q');
  g.weighted(400,820,350,'N','128');g.path('M335 849H385','value');
  g.path(`${grouped?'M1020 276':'M765 216V239'}H1056V694H920Q910 682 900 694H770V884H746`,'value');
  g.projection(835,875,160,'合并头后的输出投影',grouped?'64 头 → 8192 维':'32 头 → 4096 维','value');
  g.path('M740 984H790V920H829','value');
  g.notes=['Q / K 的 RoPE 在进入点积前完成；图中方格与条高仅表示结构，真实大小以维度标签为准。'];
  return g;
}

function mlaQuery(){
  const g=new Drawing('mla-query','MLA ① · 共享表示怎样生成两条 query 分支',
    '先把当前 token 投影成 1536 维 latent，再归一化。每个头从同一条 latent 生成内容与位置 query。',1100,810,
    'RMSNorm 调整共同输入的幅度，维度保持 1536。两条分支各有自己的投影；只有 64 维位置分支做 RoPE。');
  g.tensor(35,177,150,42,'当前 token','7168 维','neutral');
  g.projection(235,150,135,'低秩投影','7168 → 1536');g.path('M185 198H229','q');
  g.tensor(430,177,155,42,'投影后的 latent','1536 维','q');g.path('M370 198H424','q');
  g.norm(645,150,140,'1536');g.path('M585 198H635','q');
  g.tensor(900,177,155,42,'归一化后的共享 latent','1536 维','q');g.path('M795 198H894','q');
  g.path('M977.5 219V285H155V402H184','q');g.path('M977.5 285H685V402H714','index');
  g.text('每个头独立投影；下面只放大 1 个头',425,320,14);
  g.projection(190,358,160,'内容投影','1536 → 128','q');
  g.projection(720,358,160,'位置投影','1536 → 64','index');
  g.path('M350 402H470V621H431','q');g.text('内容分支保持原坐标',270,510,13,'q');
  g.path('M880 402H950V535H830','index');g.rope(765,500,70,false,false);g.path('M765 535H685V651H716','index');
  g.tensor(115,595,310,52,'内容 query','每头 128 维 · 不旋转','q',{cols:8});
  g.tensor(722.5,625,155,52,'位置 query','每头 64 维 · 已旋转','index',{cols:4});
  g.panel(45,690,1010,70,'同一条 latent 被两组投影读取；输出并不是直接切开 latent 得到的。','neutral');
  g.notes=['矩形条表示向量；内部方格为特征示意。代码中的 qr 指共享 latent，不是位置 query。'];
  return g;
}

function mlaScores(){
  const g=new Drawing('mla','MLA ② · 用格子看清一个 score 是怎样得到的',
    '固定一个头和一个历史位置：同色分支内部逐特征配对，两路各得到一个标量，再把这两个标量相加。',1100,1330,
    '两个点积把特征轴分别缩成一个数；沿所有历史位置重复，就得到 N 个 score。softmax 分配位置权重，Value 汇总保留 128 维特征。');
  g.panel(25,110,505,490,'内容匹配 · 128 维','q');g.panel(570,110,505,490,'位置匹配 · 64 维','index');
  const a=g.dotPairs(65,191,425,'128','kv','内容 query · 128 维','内容 Key · latent 投影后为 128 维');
  const b=g.dotPairs(610,191,425,'64','index','位置 query · 64 维','位置 Key · 64 维，所有头共用');
  g.text('1 个内容分数',a.x+36,584,12.5,'q','start');g.text('1 个位置分数',b.x+36,584,12.5,'index','start');
  g.path(`M${a.x} ${a.y}V628H510V650`,'q');g.path(`M${b.x} ${b.y}V628H590V650`,'index');
  g.path('M510 650H523','q');g.path('M590 650H577','index');g.op(550,650,'+','q',23);
  g.path('M575 650H670','q');g.rect(676,623,155,54,'q','operation');g.text('缩放分数',753,656,15,'q');
  g.path('M831 650H904','q');g.rect(912,632,55,36,'q','solid',.75);g.text('这个位置的 score',940,612,13,'q');
  g.path('M940 668V716H30V835H49','q');
  g.scores(55,805,310,'遍历全部历史位置','N 个 score');
  g.rect(440,803,170,58,'q','operation');g.text('softmax',525,838,17,'q','middle',600);
  g.path('M365 835H434','q');g.path('M610 835H720','value');
  g.weights(730,815,310,'转成位置权重','N 个权重 · 合计为 1');
  g.panel(25,925,1050,325,'Value 加权求和 · 用位置权重汇总内容','value');
  g.weighted(75,1010,460,'N','128','每个位置的 Value 都是 128 维');
  g.path('M890 853V902H16V1019H76','value');
  g.tensor(650,1045,350,90,'所有头分别得到输出','128 个头 × 128 特征','value',{rows:3,cols:8});
  g.path('M525 1185H595V1090H644','value');
  g.text('合并头 → 输出投影 → 7168 维',825,1190,14,'value');
  g.notes=['位置 Key 只参与打分。Value 来自 512 维 latent 的独立投影，不包含位置 Key。',
    '方格和权重条只示意运算；基础缩放按原来的 192 维，长上下文配置还会做 YaRN 修正。'];
  return g;
}

function mlaAbsorb(){
  const g=new Drawing('mla-absorb','MLA ③ · 让当前 query 去匹配共享 latent',
    '两条静态路径计算同一个内容分数。把 Key 上投影移到 query 一侧，就能直接读取共享的 512 维缓存。',1100,1250,
    '上方先为历史条目展开 Key；下方只变换当前 query。两条路径得到相同的内容分数，位置分数仍单独计算。');
  g.panel(25,108,1050,310,'数学定义：每条 latent 先生成这个头的内容 Key','neutral');
  g.tensor(55,220,155,130,'历史 latent','N 条 × 512 维','kv',{rows:5});
  g.projection(260,235,145,'Key 上投影','512 → 128','kv');g.path('M210 285H254','kv');
  g.tensor(460,220,160,130,'展开后的内容 Key','N 条 × 128 维','kv',{rows:5});g.path('M405 285H454','kv');
  g.op(755,285,'·','q',25);g.path('M620 285H725','kv');
  g.tensor(692,172,126,28,'当前内容 query','128 维','q');g.path('M755 200V255','q');
  g.path('M783 285H878','q');g.tensor(887,259,145,54,'内容分数','N 个数','q');
  g.panel(25,458,1050,330,'等价计算：只变换当前 query，历史 latent 直接参与点积','q');
  g.tensor(55,615,155,38,'当前内容 query','128 维','q');
  g.projection(260,590,145,'同一 Key 权重的转置','128 → 512','q');g.path('M210 634H254','q');
  g.tensor(460,615,160,38,'变换后的 query','512 维','q');g.path('M405 634H454','q');
  g.tensor(695,535,120,62,'共享 latent','N 条 × 512 维','cache',{rows:3,cols:5});
  g.op(755,655,'·','q',25);g.path('M620 634H681V655H725','q');g.path('M755 597V625','kv');
  g.path('M784 655H878','q');g.tensor(887,629,145,54,'相同的内容分数','N 个数','q');
  g.text('缓存里不再需要按 128 个头展开 Key / Value',550,759,14,'q');
  g.panel(25,830,1050,340,'实际保存两份共享缓存；Value 也先汇总 latent，再做上投影','cache');
  g.tensor(60,935,200,100,'latent cache','N 条 × 512 维','cache',{rows:4});
  g.tensor(305,935,100,100,'位置 Key','N 条 × 64 维','index',{rows:4,cols:3});
  g.text('每条历史只存 512 + 64 维',235,1082,13,'cache');
  g.rect(470,950,165,70,'value','operation');g.text('按注意力权重',552,978,14,'value');g.text('汇总所有 latent',552,1003,14,'value');
  g.path('M160 1035V1055H440V985H464','value');
  g.tensor(680,966,135,36,'汇总后的 latent','512 维','value');g.path('M635 985H674','value');
  g.projection(865,943,155,'Value 上投影','512 → 每头 128','value');g.path('M815 985H859','value');
  g.text('所有头共用缓存；每个头的 query、权重和输出仍不同',740,1100,14,'value');
  g.notes=['这里改变的是乘法的结合顺序。位置分支仍是 64 维，和图②一样单独打分后相加。'];
  return g;
}

function dsa(){
  const g=new Drawing('dsa','DSA · 先圈出位置，再读取这些位置的主 KV',
    '右侧 indexer 扫描全部历史，输出位置编号。左侧 MLA 只在选中的位置上计算主注意力。',1100,1150,
    '被选中的是位置，不是已经算好的主注意力权重。128 个主头共享同一组位置，各自继续计算 score 和 softmax；主缓存仍有 N 条。');
  g.panel(25,110,350,435,'主 KV 缓存 · 保留全部 N 条','cache');
  g.tensor(65,211,240,266,'共享 latent + 位置 Key','N 条 ×（512 + 64）维','kv',{rows:8,cols:9,split:8/9,selected:[1,3,5,7]});
  g.text('框中的高亮行将在后面被读取',200,520,13,'cache');
  g.panel(415,110,660,435,'Lightning indexer · 64 个 128 维小头','index');
  g.tensor(450,211,175,140,'轻量索引 Key','N 条 × 128 维','index',{rows:5});
  g.tensor(750,200,255,50,'当前 indexer query','64 个小头 × 128 维','index',{rows:2});
  g.op(710,310,'·','index',20);g.path('M625 281H650V310H685','index');g.path('M877 250V310H735','index');
  g.text('逐头点积 → ReLU → 按头加权',840,355,13,'index');
  g.scores(480,420,530,'得到 N 个粗分数','高亮表示 top-2048 选中的位置','index',[1,3,5,7]);g.path('M710 332V373','index');
  g.panel(430,592,600,95,'top-k 只返回位置编号','index');
  ['位置 2','位置 4','位置 6','位置 8…'].forEach((s,i)=>{g.rect(460+i*135,638,108,29,'index','operation');g.text(s,514+i*135,658,13,'index');});
  g.path('M745 477V585','index');
  g.tensor(65,700,240,137,'按编号取出的主 KV','M 条 ×（512 + 64）维','kv',{rows:4,cols:9,split:8/9});
  g.path('M65 405H15V768H59','kv');g.path('M430 653H348V769H311','index');
  g.text('M 不超过 2048',185,875,13,'kv');
  g.panel(385,745,690,270,'回到 MLA：只沿这 M 个位置算注意力','q');
  g.scores(420,839,160,'主分数','128 个头分别打分','q');
  g.path('M305 769H360V860H414','kv');
  g.op(637,865,'→','q',20);g.text('softmax',637,912,13,'q');
  g.weights(700,844,310,'主注意力权重','每个头沿 M 个位置归一化');g.path('M662 865H694','value');
  g.text('按权重汇总选中的 latent → Value 上投影 → 每头输出',730,965,14,'value');
  g.notes=['Indexer 扫描的仍是全部 N 条；主注意力的读取集合缩为 M 条。',
    '这是稀疏计算的逻辑结构；参考代码先算全量 scores 再 mask 的写法，不会自动省掉全量点积。'];
  return g;
}

function compressed(kind:'csa'|'hca'|'csa2'){
  const v41=kind==='csa2',hca=kind==='hca',H=v41?64:128,D=v41?5120:7168,span=v41?2:hca?128:8,ratio=v41?2:hca?128:4,top=v41?512:1024;
  const g=new Drawing(kind,`${kind.toUpperCase()} · 压缩条目与滑窗，一起参与注意力`,
    v41?'V4.1 encoder Full 层：每 2 个 token 压成 1 条，并生成可供后续层复用的全局缓存。':hca?'V4-Pro：每 128 个 token 压成 1 条，全读压缩缓存；不需要 indexer。':'V4-Pro：窗口 8、步长 4；保留近邻滑窗，再从全局压缩条目中检索。',1160,1650,
    v41?'CSA2 用归一化但未旋转的主 latent 生成索引 Key；Full 层写入共享缓存。局部和全局条目仍放进同一个 softmax。':'池化沿 token 轴压缩，512 个特征通道保留。局部与全局条目是两类独立条目，合并后共同打分与归一化。');
  g.tensor(45,192,250,76,'本层 Query',''+H+' 个头 × 512 维','q',{rows:3,cols:8,split:7/8});
  g.text(v41?'低秩投影后，末 64 维 RoPE':'低秩投影、逐头 RMS、末 64 维 RoPE',170,305,12.5,'q');
  g.tensor(370,192,245,122,'本层滑窗 KV','最近 W 条 × 512 维','kv',{rows:4,cols:8,split:7/8});g.text('W 不超过 128；由 h 独立投影并归一化',492,349,12.5,'kv');
  g.panel(685,105,450,640,'全局压缩器 · 每个特征通道独立池化','kv');
  g.pool(700,215,420,span);
  g.rect(970,613,132,32,'kv','operation');g.text('归一化',1036,635,14,'kv');g.path('M1090 535H1120V629H1108','kv');g.path('M1036 645V660H1055V695H1034','kv');
  g.tensor(790,681,240,28,'未旋转 latent','1 条 × 512 维','kv');
  g.text(`窗口 ${span}，步长 ${ratio}${kind==='csa'?'，两半重叠':''}`,910,734,12.5);
  if(!hca){
    g.panel(355,424,285,335,'indexer · 在压缩条目上选位置','index');
    g.text('query 来自共享的低秩表示',497,481,12.5,'index');
    g.tensor(388,554,220,65,v41?'从未旋转 latent 投影':'独立的 128 维压缩器','索引 Key：条目数 × 128','index',{rows:3});
    g.scores(385,675,220,'粗分数 → top-'+top,'输出压缩条目的编号','index',[1,3,5,7]);
    if(v41)g.path('M790 695H666V586H614','index');
  }else{
    g.panel(355,464,285,215,'高压缩率省去了检索','kv');
    g.text('1M token → 8192 条',497,525,16,'kv');g.text('全部读取这些压缩条目',497,568,14,'kv');g.text('没有 indexer / top-k',497,611,14,'kv');
  }
  g.rope(871,789,78);g.path('M1030 695H1110V828H948','kv');
  g.tensor(790,941,240,118,'全局 KV cache',`完整块数 × 512 维${v41?' · FP4':''}`,'cache',{rows:4,cols:8,split:7/8});g.path('M871 828H755V891H1118V1000H1036','kv');
  g.tensor(365,927,250,174,'本次可读的 KV 条目',hca?'全部压缩条目 + W 条滑窗':'选中的 M 条 + W 条滑窗','kv',{rows:6,cols:8,split:7/8,rowTones:['kv','kv','kv','value','value','value']});
  g.path('M370 253H335V1014H359','kv');
  g.path('M790 1000H621','kv');g.text(hca?'全读':'按编号读取',700,976,12.5,'kv');
  if(!hca)g.path('M497 732V800H656V958H621','index');
  g.text('每一行都同时作为 Key 和 Value',490,1135,13,'kv');
  g.panel(25,1190,1110,365,'主注意力 · 每个头各自计算权重','q');
  g.op(128,1300,'·','q',26);g.text('512 维点积并缩放',128,1360,13,'q');
  g.path('M45 230H20V1300H96','q');g.path('M365 1050H315V1240H128V1270','kv');
  g.path('M158 1300H254','q');
  g.weights(263,1280,250,'softmax + sink','全局与滑窗共用一个分母',true);
  g.path('M513 1300H582','value');
  g.weighted(590,1260,300,hca?'C+W':'M+W','512','用同一份 KV 加权汇总');
  g.path('M615 1030H656V1160H905V1340H894','value');
  g.rope(980,1280,78,true);g.path('M880 1425H942V1320H973','value');
  g.text(`8 个头为一组 → ${H/8} 组输出投影 → ${D} 维`,775,1518,14,'value');
  g.notes=[v41?'索引 Key 在主 latent 做 RoPE 前派生。decoder Full 层压缩率 1，直接投影，不做门控池化。':hca?'池化窗口不重叠。块内位置偏置加在门控分数上；每一列沿 token 方向单独做 softmax。':'相邻窗口重叠 4 个 token，两半使用不同投影切片；块内位置偏置加在门控分数上。',
    '512 维中只有末 64 维做 RoPE；K 与 V 共用同一条向量。图中格子为示意，维度标签给出真实大小。'];
  return g;
}

function sharing(){
  const g=new Drawing('csa2-sharing','CSA2 · 缓存和位置编号怎样跨层共享',
    '每层仍独立生成自己的 query、局部滑窗和输出。共享的是全局缓存，以及当前 token 的选择结果。',1100,910,
    'Full 生成缓存并检索，Reindex 使用共享缓存重新检索，Reuse 直接使用同组的选择结果。三种模式都重新计算本层的主注意力。');
  g.panel(30,118,1040,190,'共享存储 · 主 KV 与索引 Key','cache');
  g.tensor(90,212,420,62,'全局主 KV','条目数 × 512 维 · FP4','kv',{rows:3,cols:10});
  g.tensor(665,212,300,62,'索引 Key','条目数 × 128 维 · FP4','index',{rows:3});
  const modes=[{x:35,title:'Full',tone:'kv' as Tone,sub:'自己生成缓存，并选位置',last:'4 层：2 / 8 / 14 / 20'},
    {x:405,title:'Reindex',tone:'index' as Tone,sub:'读共享缓存，重新选位置',last:'4 层：24 / 28 / 32 / 36'},
    {x:775,title:'Reuse',tone:'value' as Tone,sub:'读共享缓存，沿用位置编号',last:'其余 30 个 CSA2 层'}];
  for(const mode of modes){
    g.panel(mode.x,392,290,252,mode.title,mode.tone);g.text(mode.sub,mode.x+145,455,14,mode.tone);
    if(mode.title!=='Reuse')g.scores(mode.x+35,520,220,'本层 indexer','本次 query 的位置选择',mode.tone,[1,5,7]);
    else {
      ['2','6','8','…'].forEach((s,i)=>{g.rect(mode.x+28+i*61,514,48,34,'index','operation');g.text(s,mode.x+52+i*61,537,14,'index');});
      g.text('由同组 Full / Reindex 提供',mode.x+145,583,13,'index');
    }
    g.text(mode.last,mode.x+145,625,12.5);
    g.path(`M${mode.x+145} 644V699`,mode.tone);
  }
  g.path('M180 392V336H300V280','kv');g.text('写入',200,357,12,'kv','start');
  g.path('M300 308V346H550V386','kv');g.path('M300 346H920V386','kv');
  g.panel(35,706,1030,100,'每层自己的 Query + 滑窗 + 选中的共享 KV → 本层注意力 → 本层输出','q');
  g.text('位置相同，也不代表不同层的注意力权重相同',550,774,14,'q');
  g.notes=['encoder 每 6 层一组共享；decoder 每 4 层重选一次。decoder 的重选受第 20 层候选池约束。',
    '层号从 0 开始；第 0、1 层只有滑窗。复用的是同一次 query 在前面层选的位置，不是上一个 token 的选择。'];
  return g;
}

function cache(){
  const g=new Drawing('cache','相同 1M 长度 · 全模型的全局 KV cache',
    '统一换算到 2²⁰ token；只比较缓存大小，不表示早期模型支持该上下文。横轴单位 GiB。',1100,610,
    '只计随序列长度增长的全局 KV，不含权重、滑窗和压缩器状态。早期三项按 config 与 BF16 计算，后三项按 V4.1 论文 Figure 1b 的生产缓存格式算。');
  const rows:[string,number,string][]=[['V1-7B · MHA',491520,'BF16，30 层'],['V1-67B · GQA',389120,'BF16，95 层'],['V3 · MLA',70272,'BF16，61 层'],['V3.2 · DSA',48068,'按生产缓存格式算'],['V4-Flash · CSA / HCA',3514,'按生产缓存格式算'],['V4.1-Flash · CSA2',890,'按生产缓存格式算']];
  for(const n of [0,100,200,300,400,500]){g.path(`M${320+n*1.2} 125V506`,'neutral',false,'axis');g.text(String(n),320+n*1.2,107,12);}
  rows.forEach(([name,bytes,note],i)=>{const y=146+i*60,val=bytes/1024;g.text(name,30,y+12,15,'neutral','start');g.text(note,30,y+34,12,'neutral','start');g.rect(320,y,val*1.2,29,i>3?'value':'q','solid',.75);g.text(`${val>=100?val.toFixed(0):val.toFixed(2)} GiB`,1070,y+21,15,'neutral','end');});
  g.notes=['模型层数与缓存精度不同；这张图比较实际模型，不是单个注意力算子的等配置消融。'];
  return g;
}

export const attentionDrawings={mha:classic(false),gqa:classic(true),'mla-query':mlaQuery(),mla:mlaScores(),'mla-absorb':mlaAbsorb(),dsa:dsa(),csa:compressed('csa'),hca:compressed('hca'),csa2:compressed('csa2'),'csa2-sharing':sharing(),cache:cache()};
export type AttentionKind=keyof typeof attentionDrawings;
