from pathlib import Path
import re, math, json
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR

ROOT=Path.cwd(); OUT=ROOT/'apresentacao-resultados'; PRE=OUT/'previas'; PRE.mkdir(exist_ok=True)
prs=Presentation();prs.slide_width=Inches(13.333);prs.slide_height=Inches(7.5)
prs.core_properties.title='Resultados — do estudo preliminar à campanha principal'
prs.core_properties.author='Woshington Valdeci de Sousa Rodrigues'
prs.core_properties.subject='Capítulo de resultados da tese: comparação entre estudo preliminar e campanha principal'
C={'bg':'F6F8FB','navy':'14283F','text':'20354B','muted':'5D7083','teal':'007F82','gold':'BB7A23','red':'B64B4B','line':'D9E2EB','white':'FFFFFF','pale':'E5F2F1'}
SCALE=120
FONTS={False:'/usr/share/fonts/truetype/lato/Lato-Regular.ttf',True:'/usr/share/fonts/truetype/lato/Lato-Bold.ttf'}
records=[]; current=None

def font(sz,bold=False):return ImageFont.truetype(FONTS[bold],round(sz*SCALE/72))
def rect(x,y,w,h,color,r=0):
 sh=current['slide'].shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if r else MSO_SHAPE.RECTANGLE,Inches(x),Inches(y),Inches(w),Inches(h));sh.fill.solid();sh.fill.fore_color.rgb=RGBColor.from_string(C.get(color,color));sh.line.fill.background()
 if r:
  try:sh.adjustments[0]=.12
  except:pass
 current['draw'].rounded_rectangle((round(x*SCALE),round(y*SCALE),round((x+w)*SCALE),round((y+h)*SCALE)),radius=round(r*SCALE),fill='#'+C.get(color,color))
 return sh

def wrap(text,w,sz,bold=False):
 f=font(sz,bold);out=[]
 for line in str(text).split('\n'):
  words=line.split();cur=''
  if not words:out.append('');continue
  for wd in words:
   test=(cur+' '+wd).strip()
   if cur and f.getlength(test)>w*SCALE:out.append(cur);cur=wd
   else:cur=test
  out.append(cur)
 return out

def text(x,y,w,h,content,sz=20,color='text',bold=False):
 lines=wrap(content,w,sz,bold);lineh=sz/72*1.14
 if len(lines)*lineh>h+.07:raise ValueError(f'Slide {len(records)}: texte déborde {content[:70]} ({len(lines)*lineh:.2f}>{h})')
 tb=current['slide'].shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h));tf=tb.text_frame;tf.word_wrap=False
 tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0
 for i,line in enumerate(lines):
  p=tf.paragraphs[0] if i==0 else tf.add_paragraph();p.text=line;p.font.name='Lato';p.font.size=Pt(sz);p.font.bold=bold;p.font.color.rgb=RGBColor.from_string(C.get(color,color));p.space_after=Pt(0);p.line_spacing=1.14
  current['draw'].text((round(x*SCALE),round((y+i*lineh)*SCALE)),line,font=font(sz,bold),fill='#'+C.get(color,color),stroke_width=0)
 current['texts'].append({'text':content,'x':x,'y':y,'w':w,'h':h})

def line(x1,y1,x2,y2,col='line',thick=.015):
 if abs(y2-y1)<.001:rect(x1,y1,x2-x1,thick,col)
 else:
  sh=current['slide'].shapes.add_connector(1,Inches(x1),Inches(y1),Inches(x2),Inches(y2));sh.line.color.rgb=RGBColor.from_string(C.get(col,col));sh.line.width=Pt(thick*72)
  current['draw'].line((x1*SCALE,y1*SCALE,x2*SCALE,y2*SCALE),fill='#'+C.get(col,col),width=max(1,round(thick*SCALE)))

def slide(section,title,subtitle='',source='',notes=''):
 global current
 sl=prs.slides.add_slide(prs.slide_layouts[6]);im=Image.new('RGB',(round(13.333*SCALE),round(7.5*SCALE)),'#'+C['bg'])
 current={'slide':sl,'image':im,'draw':ImageDraw.Draw(im),'title':title,'source':source,'notes':notes,'texts':[]};records.append(current)
 rect(0,0,13.333,.10,'teal');text(.6,.28,11,.25,section.upper(),11,'teal',True)
 text(.6,.77,12.1,.58,title,28,'navy',True)
 if subtitle:text(.6,1.48,12,.5,subtitle,16,'muted')
 line(.6,7.02,12.72,7.02);text(.6,7.13,11.3,.22,source or 'Capítulo 5 · Resultados',10,'muted');text(12.20,7.11,.6,.26,f'{len(records):02}',11,'muted',True)
 sl.notes_slide.notes_text_frame.text=notes+'\n\nFonte na tese: '+source
 return current

def banner(msg,y=6.24,color='teal'):
 rect(.6,y,12.12,.52,'pale',.08);text(.8,y+.12,11.7,.32,msg,16,color,True)
def card(x,y,w,h,title,value,body='',col='teal'):
 rect(x,y,w,h,'white',.1);rect(x,y,.045,h,col);text(x+.22,y+.20,w-.42,.35,title,16,'muted',True);text(x+.22,y+.72,w-.42,.64,value,32,col,True)
 if body:text(x+.22,y+1.5,w-.42,h-1.65,body,17)
def table(headers,rows,widths,x=.6,y=2.12,rowh=.58,sz=16):
 hh=.83 if any('\n' in h for h in headers) else .57
 pos=x;rect(x,y,sum(widths),hh,'navy')
 for h,w in zip(headers,widths):text(pos+.12,y+.13,w-.22,hh-.15,h,sz,'white',True);pos+=w
 for idx,row in enumerate(rows):
  yy=y+hh+idx*rowh;rect(x,yy,sum(widths),rowh,'white' if idx%2==0 else 'EAF0F6');pos=x
  for value,w in zip(row,widths):text(pos+.12,yy+.12,w-.22,rowh-.16,str(value),sz,'text',idx==0);pos+=w
 return y+hh+len(rows)*rowh

def bullet(x,y,w,title,body,col='teal',h=1.0):
 rect(x,y+.04,.08,.25,col);text(x+.24,y,w-.24,.38,title,21,'navy',True);text(x+.24,y+.48,w-.24,h,body,18)
def picture(path,x,y,w,h,crop=None):
 im=Image.open(path).convert('RGB')
 if crop:im=im.crop(tuple(round(v) for v in crop))
 iw,ih=im.size;factor=min(w/iw,h/ih);dw,dh=iw*factor,ih*factor;xx=x+(w-dw)/2;yy=y+(h-dh)/2
 if crop:
  temp=PRE/('crop-'+str(len(records))+'.png');im.save(temp);path=temp
 current['slide'].shapes.add_picture(str(path),Inches(xx),Inches(yy),width=Inches(dw),height=Inches(dh))
 thumb=im.resize((max(1,round(dw*SCALE)),max(1,round(dh*SCALE))),Image.LANCZOS);current['image'].paste(thumb,(round(xx*SCALE),round(yy*SCALE)))

def forest(labels,vals,los,his,x=4.1,y=2.28,w=6.5,row=.67,lo=.82,hi=.92):
 for tick in [lo+i*.02 for i in range(round((hi-lo)/.02)+1)]:
  xx=x+(tick-lo)/(hi-lo)*w;line(xx,y-.03,xx,y+len(labels)*row-.10,'line',.01);text(xx-.18,y+len(labels)*row+.05,.65,.28,f'{tick:.2f}'.replace('.',','),12,'muted')
 for i,(lab,v,l,h) in enumerate(zip(labels,vals,los,his)):
  yy=y+i*row+.16;col='teal' if i==0 else '5E7D9A';text(.75,yy-.02,3.2,.4,lab,18,'navy',i==0)
  xa=x+(l-lo)/(hi-lo)*w;xb=x+(h-lo)/(hi-lo)*w;xx=x+(v-lo)/(hi-lo)*w
  line(xa,yy+.1,xb,yy+.1,col,.035);rect(xx-.045,yy+.055,.09,.09,col)
  text(x+w+.25,yy-.06,1.3,.5,f'{v:.3f}'.replace('.',','),20,col,True)
 text(x+2.4,y+len(labels)*row+.45,3,.3,'QWK · teste · IC 95%',14,'muted')

def matrix(label,values,x,y,size=3.55):
 text(x,y,size,.35,label,19,'navy',True);cell=size/6;top=y+.7
 for j in range(6):text(x+j*cell+.17,y+.42,.4,.25,str(j),12,'muted')
 for i,row in enumerate(values):
  text(x-.23,top+i*cell+.17,.25,.25,str(i),12,'muted')
  for j,v in enumerate(row):
   t=v/.95;a=(238,245,247);b=(0,111,119);rgb=''.join(f'{round(a[k]+(b[k]-a[k])*t):02X}' for k in range(3))
   rect(x+j*cell,top+i*cell,cell-.018,cell-.018,rgb)
   text(x+j*cell+.06,top+i*cell+.18,cell-.08,.25,f'{v:.2f}'.replace('.',','),12,'white' if v>.5 else 'text',i==j)

# 01
slide('Resultados da tese','Do estudo preliminar à campanha principal','Graduação ISUP em lâminas do PANDA · Woshington Valdeci de Sousa Rodrigues',source='Capítulo 5 · Estudo preliminar, campanha principal e estudos de caso',notes='Apresentação restrita aos resultados. Os valores do estudo preliminar e da campanha principal foram obtidos sob protocolos distintos; as diferenças são descritivas, não estimativas causais de ganho. Não há análise de tempo ou recursos computacionais.')
card(.6,2.35,3.8,3.25,'PRELIMINAR · HÍBRIDA','0,856','QWK · EfficientNet-B0\nAccuracy: 0,669')
card(4.75,2.35,3.8,3.25,'PRINCIPAL · INDIVIDUAL','0,892','QWK · EfficientNet-B1\nAccuracy: 0,731')
card(8.9,2.35,3.8,3.25,'PRINCIPAL · ENSEMBLE','0,892','QWK · B1 + B7 + B6\nAccuracy: 0,740')
banner('A evolução dos resultados exige considerar a mudança de protocolo.')
#02
slide('Leitura da comparação','O que pode ser comparado entre as duas fases?','A fase preliminar estabeleceu escolhas; a campanha principal testou sua abrangência.',source='Seções 5.2–5.4 · Estudo preliminar e otimização por família',notes='Não apresentar o contraste entre fases como uma ablação. A filtragem e a formulação de perda foram avaliadas com EfficientNet-B0 no estudo preliminar. A campanha principal selecionou arquitetura e hiperparâmetros em validação e avaliou o teste independente.')
table(['Dimensão','Estudo preliminar','Campanha principal'],[['Arquiteturas','EfficientNet-B0','24 arquiteturas · 5 famílias'],['Otimização','Grid search · 3 variáveis','Busca bayesiana por arquitetura'],['Métricas','QWK e accuracy','Seis métricas complementares'],['Papel da filtragem','Escolha da remoção de 20%','Proporção mantida fixa'],['Comparação final','Configurações preliminares','Teste independente · n = 1.587']],[2.3,4.5,5.32],rowh=.64,sz=16)
banner('Comparação descritiva entre fases; atribuição de ganho depende de ablação controlada.')
#03
slide('Estudo preliminar · filtragem','Remover mais amostras difíceis reduziu o QWK','Triagem com cinco repetições e validação não filtrada.',source='Tabela: QWK de validação por cenário de remoção',notes='Os percentuais incidem sobre as hard samples, e não sobre todas as lâminas. Nesta triagem a remoção foi aplicada apenas aos folds de ajuste, com 707 hard samples. Os cenários 0% e 20% tiveram resultados próximos; 50% e 100% foram descartados. No treinamento completo, 20% superou 0% em valores pontuais.')
table(['Remoção das hard samples','Lâminas removidas','QWK · média ± DP'],[['0%','0','0,848 ± 0,005'],['20%','141','0,847 ± 0,005'],['50%','353','0,833 ± 0,008'],['100%','707','0,832 ± 0,004']],[5.0,3.0,4.12],rowh=.65,sz=18)
bullet(.8,5.55,11.7,'Decisão: manter 20% como candidata','A alta entropia reúne ruído potencial e casos difíceis que ainda são informativos.',h=.55)
#04
slide('Estudo preliminar · perda','A formulação híbrida obteve o melhor resultado preliminar','EfficientNet-B0 · configurações avaliadas sob o protocolo preliminar.',source='Tabela: impacto incremental das estratégias na EfficientNet-B0',notes='Não interpretar a ordenação das linhas como isolamento causal de cada efeito. Os intervalos da tabela original se sobrepõem. Na BCE com remoção, o ganho pontual de accuracy foi de 4,6 pontos percentuais em relação ao baseline. A híbrida atingiu QWK 0,856 e accuracy 0,669.')
table(['Configuração','QWK','IC 95% · QWK','Accuracy'],[['BCE · baseline','0,826','[0,806; 0,846]','0,592'],['BCE + remoção','0,833','[0,812; 0,853]','0,638'],['Perda ordinal','0,851','[0,833; 0,869]','0,608'],['Ordinal + focal','0,856','[0,833; 0,876]','0,669']],[4.7,1.6,3.0,2.82],rowh=.70,sz=18)
banner('A perda ordinal elevou o QWK; o mecanismo focal também recuperou a accuracy.')
#05
slide('Estudo preliminar · distribuição dos erros','A perda ordinal concentrou os erros em graus vizinhos','BCE à esquerda; perda ordinal à direita. Matrizes normalizadas.',source='Figura: matrizes de confusão dos modelos com BCE e perda ordinal',notes='A redistribuição das confusões explica por que o QWK pode aumentar mesmo quando a accuracy cai. A diagonal isolada não resume a gravidade ordinal dos erros. A imagem foi reutilizada da tese, sem alterar seus valores.')
picture(ROOT/'figuras/confusion_matrices_baseline.png',.85,2.05,11.65,4.4)
#06
slide('Da hipótese à verificação','Duas escolhas preliminares chegaram à campanha principal','A extensão do estudo permitiu rever o alcance das conclusões iniciais.',source='Seções: conclusões do estudo preliminar e análise transversal da perda',notes='Na campanha principal, a filtragem removeu 180 lâminas, aproximadamente 2% do treinamento completo: 142 dos folds de ajuste e 38 da validação. A proporção de remoção não foi otimizada por arquitetura. A ativação do termo ordinal passou a integrar a busca.')
bullet(.8,2.25,5.6,'Filtragem por entropia','20% das hard samples mantidos como referência. Na campanha: 180 lâminas removidas, cerca de 2% do treinamento.',h=1.65)
bullet(6.95,2.25,5.55,'Formulação da perda','A presença do termo ordinal passou a ser uma variável da busca, permitindo testar sua necessidade por arquitetura.',h=1.65)
banner('A proporção de remoção foi mantida; a preferência pelo termo ordinal foi colocada à prova.',y=5.85)
#07
slide('Campanha principal · arquiteturas','EfficientNet-B1 teve o maior QWK pontual no teste','As melhores variantes apresentaram intervalos de confiança sobrepostos.',source='Tabela: desempenho da melhor arquitetura de cada família',notes='Seleção por validação, não por teste. Sobreposição dos intervalos não demonstra equivalência. Os resultados não estabelecem uma separação clara entre os melhores modelos das famílias. EfficientNet-B1 também liderou a validação com QWK 0,893.')
forest(['EfficientNet-B1','ConvNeXt-Tiny','Swin-Base','ResNet-18','DenseNet-201'],[.892,.869,.878,.878,.879],[.872,.846,.856,.857,.858],[.909,.890,.897,.896,.898])
banner('Maior escala não garantiu melhor desempenho; houve colapsos em ConvNeXt-Small e Swin-Small.')
#08
slide('Campanha principal · melhor individual','Seis métricas descrevem a EfficientNet-B1','Teste independente · 1.587 lâminas · seleção do ponto de verificação na validação.',source='Tabelas: teste da EfficientNet e comparação entre famílias',notes='QWK: IC 95% [0,872; 0,909]. Accuracy: 0,731. Adjacent accuracy: 0,945. As métricas macro atribuem o mesmo peso aos seis graus ISUP. Erros não adjacentes correspondem a 1 − adjacent accuracy: 5,5% das lâminas.')
metrics=[('QWK','0,892'),('Accuracy','0,731'),('Adjacent accuracy','0,945'),('Macro-precision','0,696'),('Macro-recall','0,678'),('Macro-F1','0,683')]
for i,(name,val) in enumerate(metrics):
 x=.6+(i%3)*4.15;y=2.12+(i//3)*1.78;rect(x,y,3.8,1.54,'white',.08);text(x+.2,y+.16,3.4,.35,name,17,'muted',True);text(x+.2,y+.65,3.4,.65,val,32,'teal',True)
banner('5,5% das lâminas foram classificadas a dois ou mais graus do rótulo.')
#09
slide('Campanha principal · termo ordinal','A busca manteve o termo ordinal em 11 de 24 arquiteturas','O resultado preliminar não se tornou uma preferência geral da campanha.',source='Tabela: frequência de seleção do termo ordinal',notes='A análise de erros não adjacentes na validação, excluindo colapsos, foi semelhante entre configurações com e sem o termo: 6,3% versus 6,4%. A codificação cumulativa é comum às configurações. A atribuição do efeito ao termo de distância requer ablação controlada. A busca limitada e a semente compartilhada restringem a conclusão.')
table(['Família','Termo ordinal selecionado','Proporção'],[['EfficientNet','3 / 8','37,5%'],['ConvNeXt','3 / 4','75,0%'],['Swin','1 / 3','33,3%'],['ResNet','2 / 5','40,0%'],['DenseNet','2 / 4','50,0%']],[4.0,5.0,3.12],rowh=.56,sz=17)
banner('A contribuição isolada do termo de distância ordinal permanece dependente de ablação.')
#10
slide('Campanha principal · confusões','Os graus intermediários concentram a dificuldade','Matrizes de teste normalizadas por linha: grau verdadeiro × grau predito.',source='Figura: matrizes de confusão das melhores arquiteturas no teste',notes='Valores extraídos das matrizes da seção de comparação entre famílias. A EfficientNet-B1 tem recall 0,455 no ISUP 2. As matrizes usam três casas decimais na tese; a apresentação arredonda para duas. A distribuição das confusões é semelhante entre famílias.')
b1=[[.914,.065,.009,.007,.002,.002],[.085,.815,.080,.018,.003,0],[.010,.340,.455,.145,.050,0],[.022,.043,.119,.611,.151,.054],[.037,.027,.048,.176,.631,.080],[.022,.016,0,.049,.272,.641]]
cn=[[.928,.042,.012,.009,.005,.005],[.128,.737,.120,.015,0,0],[.010,.280,.480,.180,.035,.015],[.032,.027,.135,.476,.227,.103],[.048,.032,.037,.155,.465,.262],[.038,.011,.016,.060,.152,.723]]
sw=[[.917,.053,.012,.005,.009,.005],[.073,.794,.120,.010,0,.003],[.015,.295,.500,.170,.015,.005],[.027,.054,.114,.535,.216,.054],[.021,.048,.021,.198,.588,.123],[.027,.011,.011,.103,.277,.571]]
for x,lab,mat in zip([.9,5.0,9.1],['EfficientNet-B1','ConvNeXt-Tiny','Swin-Base'],[b1,cn,sw]):matrix(lab,mat,x,2.1,3.35)
banner('ISUP 2–4 permanecem mais difíceis, mesmo após otimização por arquitetura.',y=6.45)
#11
slide('Campanha principal · relevância clínica','Os limiares clínicos mostram compromissos diferentes','Teste · câncer clinicamente significativo: ISUP ≥ 2.',source='Tabela: sensitivity e specificity das melhores variantes nos limiares clínicos',notes='A EfficientNet-B1 combina sensitivity 0,866 com specificity 0,941. DenseNet-201 apresenta sensitivity 0,901 e specificity 0,907. Os intervalos se sobrepõem; a escolha clínica depende da consequência dos falsos negativos e falsos positivos. O estudo preliminar não reportou estas métricas.')
card(.6,2.2,5.85,3.35,'EFFICIENTNET-B1','0,866 / 0,941','Sensitivity / specificity\nMaior specificity entre as cinco variantes.')
card(6.8,2.2,5.9,3.35,'DENSENET-201','0,901 / 0,907','Sensitivity / specificity\nMaior sensitivity entre as cinco variantes.')
banner('A campanha ampliou a análise além de QWK e accuracy, únicos reportados no preliminar.')
#12
slide('Representação da entrada · cores','As alternativas de cor não mostraram ganho consistente','QWK no teste · hiperparâmetros herdados da configuração RGB.',source='Tabela: desempenho sob diferentes codificações de cor',notes='Quatro famílias avaliadas; Swin não foi incluída. As cores alternativas reutilizam hiperparâmetros selecionados em RGB e pesos pré-treinados em imagens naturais. Não afirmar que RGB venceu cada comparação pontual: ConvNeXt-Tiny teve HED 0,876 versus RGB 0,869. Não houve ganho consistente; 16 das 20 alternativas foram significativamente inferiores conforme a análise do capítulo.')
table(['Modelo','RGB','XYZ','HED','HSV','LUV','CLAHE'],[['EfficientNet-B1','0,892','0,872','0,850','0,871','0,873','0,880'],['ConvNeXt-Tiny','0,869','0,872','0,876','0,846','0,847','0,865'],['ResNet-18','0,878','0,856','0,841','0,856','0,852','0,860'],['DenseNet-201','0,879','0,857','0,844','0,841','0,865','0,862']],[3.05,1.51,1.51,1.51,1.51,1.51,1.52],rowh=.7,sz=16)
banner('RGB foi mantido; a comparação mede a troca de codificação sob uma configuração fixa.')
#13
slide('Representação da entrada · composição','Reduzir a resolução prejudicou a graduação','EfficientNet-B1 · comparação pareada com a entrada de referência.',source='Tabela: desempenho sob diferentes composições da entrada',notes='As três variantes usam grade 6 × 6. A sobreposição disponível veio de execução anterior com busca própria que selecionou os mesmos hiperparâmetros de referência. O intervalo pareado da sobreposição inclui zero; o do redimensionamento é inteiramente negativo. A variante redimensionada mantém 36 regiões selecionadas de 49 candidatas; não representa 49 regiões na entrada.')
table(['Composição','QWK · teste','ΔQWK','IC 95% · diferença'],[['Referência · 1536 × 1536','0,892','—','—'],['Sobreposição · 10%','0,885','−0,007','[−0,018; 0,004]'],['Resize · 75% da aresta','0,862','−0,030','[−0,044; −0,015]']],[4.65,2.0,1.75,3.72],rowh=.8,sz=17)
bullet(.85,5.45,11.6,'Decisão: preservar os recortes em resolução nativa','A sobreposição foi inconclusiva; a redução de resolução apresentou perda detectável.',h=.6)
#14a
slide('Ensemble · quem é o ensemble intrafamília','O ensemble intrafamília reúne EfficientNet-B1, B7 e B6','As três melhores variantes da família EfficientNet na validação · média das probabilidades ordinais.',source='Tabela: membros do ensemble e pesos de ponderação',notes='Intrafamília = três melhores variantes da família de melhor desempenho, escolhidas pelo kappa de validação. Cada membro produz as cinco probabilidades cumulativas P(ISUP ≥ k); a média é feita limiar a limiar e decodificada pela soma das probabilidades acima de 0,5. Os pesos derivados do kappa de validação ficam entre 0,332 e 0,335, por isso weighted mean produz as mesmas predições que mean. Os membros compartilham família, pipeline, dados e perda; diferem em escala da rede e hiperparâmetros, o que limita a diversidade.')
table(['Membro','Papel','QWK · validação','QWK · teste','Peso π'],[['EfficientNet-B1','Melhor individual','0,893','0,892','0,335'],['EfficientNet-B7','2º na validação','0,886','0,883','0,333'],['EfficientNet-B6','3º na validação','0,883','0,873','0,332']],[3.3,2.9,2.2,2.0,1.72],rowh=.72,sz=17)
bullet(.8,5.1,11.7,'Como a decisão é tomada','Média de P(ISUP ≥ k) por limiar; grau = número de limiares com média > 0,5.',h=.5)
banner('Mesma família e mesmo pipeline: os membros diferem só em escala e hiperparâmetros.')
#14b
slide('Ensemble · quem é o ensemble interfamílias','O ensemble interfamílias reúne a melhor variante de cada família','Cinco arquiteturas selecionadas pela validação · mesma média das probabilidades ordinais.',source='Tabela: membros do ensemble e pesos de ponderação',notes='Interfamílias = melhor variante de cada uma das cinco famílias pelo kappa de validação: EfficientNet-B1, ConvNeXt-Tiny, Swin-Base, ResNet-18 e DenseNet-201. A B1 é o único membro comum às duas composições. Pesos entre 0,199 e 0,202: weighted mean difere de mean em uma única lâmina de teste. Na validação, inter (0,899) e intra (0,898) diferem em 0,001; a tese adotou a intrafamília por usar três redes em vez de cinco. A comparação inter × intra que segue é descritiva.')
table(['Membro','Família','QWK · validação','QWK · teste','Peso π'],[['EfficientNet-B1','EfficientNet','0,893','0,892','0,202'],['ConvNeXt-Tiny','ConvNeXt','0,879','0,869','0,200'],['Swin-Base','Swin','0,880','0,878','0,200'],['ResNet-18','ResNet','0,876','0,878','0,199'],['DenseNet-201','DenseNet','0,880','0,879','0,200']],[3.3,2.9,2.2,2.0,1.72],rowh=.52,sz=17)
text(.7,5.48,11.8,.5,'B1 é o único membro comum à intrafamília · pesos quase iguais · não adotado: validação 0,899 contra 0,898 da intra, com cinco redes em vez de três.',15,'muted')
banner('Diversidade de arquitetura (CNN e transformer), mas mesmo pipeline, dados e perda.')
#14
slide('Ensemble · composição','Combinar modelos trouxe melhorias pontuais pequenas','Média das probabilidades · teste independente.',source='Tabela: desempenho das composições de ensemble no teste',notes='Intrafamília: EfficientNet-B1, B7 e B6. Interfamílias: B1, ConvNeXt-Tiny, Swin-Base, ResNet-18 e DenseNet-201. A seleção foi feita pela validação. O QWK pontual de 0,896 da composição interfamílias não demonstra superioridade estatística. A composição intrafamília foi adotada com três membros.')
table(['Configuração','QWK','ΔQWK · IC 95% vs B1','Accuracy','Adj. acc.','Macro-F1'],[['Individual · B1','0,892','—','0,731','0,945','0,683'],['Intra · B1 + B7 + B6','0,892','−0,001 [−0,011; 0,009]','0,740','0,949','0,693'],['Inter · 5 famílias','0,896','+0,004 [−0,007; 0,013]','0,738','0,951','0,685']],[3.3,1.2,3.4,1.45,1.4,1.37],rowh=.83,sz=16)
banner('Nenhuma das duas composições demonstrou ganho de QWK sobre a B1 isolada.')
#15
slide('Ensemble · regras de agregação','O melhor valor de teste não pode definir a estratégia','Oito regras comparadas · composição intrafamília.',source='Tabela: desempenho das oito estratégias de combinação',notes='A média foi selecionada como estratégia de operação; a escolha não deve usar o maior valor observado no teste. Weighted vote foi a pior regra fixa sem viés na validação e teve ΔQWK positivo no teste; selecioná-la por esse resultado usaria o teste para seleção. A validação de meta-aprendizes foi estimada por validação cruzada em cinco folds. O stacking não deve ser comparado como se seu kappa de validação fosse estimado do mesmo modo das regras fixas.')
rows=[['Mean','0,898','0,892','Adotada'],['Weighted mean','0,898','0,892','Igual à média'],['Max','0,890','0,885','Superestima o grau'],['Majority vote','0,898','0,894','Próxima à mediana'],['Weighted vote','0,893','0,899','Não escolher pelo teste'],['Median','0,898','0,894','Sem ganho claro'],['Boosting','0,888','0,889','Sem vantagem'],['Stacking LR','0,900*','0,896','Meta-aprendiz']]
table(['Regra','QWK · val.','QWK · teste','Leitura'],rows,[3.55,2.15,2.15,4.27],y=2.05,rowh=.43,sz=14)
text(.7,6.22,11.8,.38,'* Validação cruzada em cinco folds para os meta-aprendizes.',14,'muted')
#16
slide('Ensemble · complementaridade','116 correções e 102 novos erros: saldo de 14 lâminas','Comparação entre a média intrafamília e a EfficientNet-B1 no teste.',source='Seção: análise de complementaridade do ensemble',notes='A média corrigiu 116 erros da B1, mas errou 102 lâminas que a B1 acertava. Nas 883 lâminas em que os três membros acertavam não introduziu erro. Os erros não adjacentes passaram de 88 para 81; este contraste descritivo não substitui o intervalo pareado. ΔQWK = −0,001 [−0,011; 0,009]. Diferenças por arredondamento explicam QWK 0,892 nos dois modelos.')
card(.6,2.12,3.8,3.2,'ERROS DA B1 CORRIGIDOS','116','Lâminas recuperadas pelo ensemble.')
card(4.75,2.12,3.8,3.2,'NOVOS ERROS','102','Lâminas corretas na B1 que passaram a ser erradas.',col='red')
card(8.9,2.12,3.8,3.2,'ERROS NÃO ADJACENTES','88 → 81','De 5,5% para 5,1% das lâminas.')
banner('ΔQWK pareado: −0,001 · IC 95% [−0,011; 0,009].')
#16a
slide('Ensemble · concordância dos membros','883 lâminas com acerto unânime, 216 com erro unânime','Teste · 1.587 lâminas · número de membros (B1, B7, B6) que acertam o grau.',source='Seção: análise de complementaridade do ensemble; predições de teste',notes='Nos extremos o ensemble apenas repete os membros: nas 883 lâminas de acerto unânime não introduziu erro; nas 216 de erro unânime acertou apenas 3. O efeito da média aparece nas 488 lâminas disputadas (1 ou 2 membros corretos). Quando dois acertam, a média acerta 88%; quando apenas um acerta, recupera 21,6%.')
table(['Membros que acertam','Lâminas','% do teste','Ensemble acerta'],[['3 de 3 · todos acertam','883','55,6%','883 (100%)'],['2 de 3','275','17,3%','242 (88,0%)'],['1 de 3','213','13,4%','46 (21,6%)'],['0 de 3 · ninguém acerta','216','13,6%','3 (1,4%)']],[4.6,2.2,2.3,3.02],rowh=.72,sz=18)
banner('A média só atua onde há desacordo; nos extremos repete o que os membros decidiram.')
#16b
slide('Ensemble · onde todos erram e todos acertam','Erros unânimes concentram-se nos graus intermediários','Teste · lâminas de cada grau ISUP com acerto ou erro de todos os membros (intra: 3 · inter: 5).',source='Predições de teste dos membros do ensemble intrafamília',notes='Acerto unânime domina ISUP 0 e 1 (80,6% e 64,7%) e cai para cerca de um quarto no ISUP 2. O erro unânime é máximo no ISUP 2 (28%) e fica entre 17% e 22% nos graus 3 a 5. Nas 216 lâminas de erro unânime, 102 são Karolinska e 114 Radboud; nas 883 de acerto unânime, 506 e 377. Na interfamílias o padrão se repete: erro unânime máximo no ISUP 2 (22%) e acerto unânime dominante no ISUP 0 (76%).')
table(['ISUP','Lâminas','Todos acertam\nintra','Todos acertam\ninter','Ninguém acerta\nintra','Ninguém acerta\ninter'],[['0','432','348 (81%)','330 (76%)','18 (4%)','6 (1%)'],['1','399','258 (65%)','211 (53%)','33 (8%)','18 (5%)'],['2','200','51 (26%)','27 (14%)','56 (28%)','44 (22%)'],['3','185','59 (32%)','33 (18%)','37 (20%)','36 (19%)'],['4','187','78 (42%)','46 (25%)','41 (22%)','32 (17%)'],['5','184','89 (48%)','76 (41%)','31 (17%)','25 (14%)']],[1.2,1.6,2.33,2.33,2.33,2.33],rowh=.5,sz=16)
banner('O consenso correto é típico de lâminas benignas ou ISUP 1; ISUP 2 é o grau mais disputado.')
#16c
slide('Ensemble · anatomia dos erros unânimes','Os 216 erros unânimes não podem ser corrigidos pela média','Quando os três membros erram, em geral erram do mesmo modo.',source='Predições de teste dos membros do ensemble intrafamília',notes='Em 145 das 216 lâminas os três membros predizem o mesmo grau errado. Essas lâminas respondem por 68 dos 81 erros não adjacentes do ensemble (84%). Em 137 o ensemble subestima o grau e em 76 superestima. Em 66, uma lâmina clinicamente significativa (ISUP ≥ 2) recebe ISUP ≤ 1. Nenhuma regra de agregação sobre esses três membros recupera um sinal que nenhum deles produz.')
card(.6,2.12,3.8,3.35,'MESMO ERRO NOS TRÊS','145 / 216','Os três membros predizem o mesmo grau errado.',col='red')
card(4.75,2.12,3.8,3.35,'ERROS NÃO ADJACENTES','68 / 81','84% dos erros de 2+ graus do ensemble vêm daqui.',col='red')
card(8.9,2.12,3.8,3.35,'ISUP ≥ 2 → ISUP ≤ 1','66','Falsos negativos clínicos; 137 subestimam e 76 superestimam.',col='red')
banner('Baixa diversidade: o erro mais grave é compartilhado e antecede a agregação.',color='red')
#16x
slide('Ensemble · intra × inter','Mais famílias reduzem o erro unânime, não o saldo','Teste · 1.587 lâminas · média das probabilidades nas duas composições.',source='Predições de teste das composições intrafamília e interfamílias',notes='Com cinco famílias, o erro unânime cai de 216 para 161 lâminas e o mesmo grau errado em todos cai de 145 para 74: a diversidade de arquitetura existe. Mas o acerto unânime também cai (883 para 723), e o saldo de correções sobre a B1 fica semelhante (+14 e +11). Os erros não adjacentes passam de 88 (B1) para 81 (intra) e 77 (inter). Os grupos unânimes não são comparáveis em tamanho, pois ter cinco membros torna a unanimidade mais difícil.')
table(['Indicador','Intra · 3 membros','Inter · 5 membros'],[['Todos os membros acertam','883 (55,6%)','723 (45,6%)'],['Nenhum membro acerta','216 (13,6%)','161 (10,1%)'],['… com o mesmo grau errado em todos','145','74'],['Ensemble acerta onde ninguém acerta','3','4'],['Erros da B1 corrigidos / novos erros','116 / 102 (+14)','130 / 119 (+11)'],['Erros não adjacentes (B1: 88)','81','77']],[5.6,3.26,3.26],rowh=.55,sz=17)
banner('A diversidade entre famílias aparece nos erros, mas quase não muda o resultado da média.')
#16d
slide('Ensemble · erros que sobrevivem às duas composições','119 lâminas são erradas por todos os sete modelos','Cruzamento dos erros unânimes da intra (3 membros) e da inter (5 membros); a B1 é comum às duas.',source='Predições de teste das composições intrafamília e interfamílias',notes='Das 216 lâminas com erro unânime na intrafamília, a média interfamílias acerta 34: trocar de composição recupera parte delas. Mas 119 lâminas são erradas por todos os sete modelos distintos das duas composições (B1, B7, B6, ConvNeXt-Tiny, Swin-Base, ResNet-18 e DenseNet-201). As médias intra e inter divergem em 265 lâminas; a intra acerta sozinha 114 e a inter 111, por isso o efeito líquido é quase nulo. No grupo de erro unânime da inter, 46 lâminas ISUP ≥ 2 recebem ISUP ≤ 1.')
card(.6,2.12,3.8,3.35,'ERRO NOS 7 MODELOS','119','Lâminas erradas pelos 7 modelos das duas composições.',col='red')
card(4.75,2.12,3.8,3.35,'RECUPERADAS PELA INTER','34 / 216','Erros unânimes da intra que a média inter acerta.')
card(8.9,2.12,3.8,3.35,'SÓ INTRA × SÓ INTER','114 × 111','Lâminas que apenas uma das médias acerta.',col='gold')
banner('Mudar de família troca quais lâminas são acertadas, sem aumentar o total.')
#17
slide('Estudos de caso · ninguém acertou × todos acertaram','Dois extremos examinados com Grad-CAM e oclusão','Lâminas do Radboud · predições dos três membros e da média intrafamília.',source='Tabela: predições nos estudos de caso',notes='Os casos são ilustrativos, não uma amostra representativa do desempenho. Caso 1 representa o grupo de 216 erros unânimes: ISUP 5 (Gleason 5+5) predito como 0 por todos. Caso 3 representa o grupo de 883 acertos unânimes: ISUP 1 (Gleason 3+3). Os outros dois casos da tese (erro adjacente corrigido pela média e discordância) ficam como apoio; o caso 4 aparece adiante. Na interfamílias: o caso 1 continua errado (ResNet-18 e DenseNet-201 sobem só para ISUP 1); o caso 4 passa a ser acertado, porque ConvNeXt-Tiny, Swin-Base e DenseNet-201 predizem ISUP 5. O Grad-CAM existente cobre apenas os membros da intrafamília.')
table(['Caso','Grupo (intra)','ISUP real','B1','B7','B6','Intra','Inter'],[['1','Ninguém acerta','5','0','0','0','0','0'],['3','Todos acertam','1','1','1','1','1','1'],['4','Discordância','5','4','4','5','4','5']],[1.0,3.3,1.7,1.1,1.1,1.1,1.4,1.42],rowh=.76,sz=18)
text(.7,5.0,11.8,.7,'Inter, por membro (B1 · ConvNeXt-T · Swin-B · ResNet-18 · DenseNet-201): caso 1 → 0 · 0 · 0 · 1 · 1; caso 3 → 1 em todos; caso 4 → 4 · 5 · 5 · 4 · 5.',15,'muted')
banner('Concordância entre modelos não garante acerto; maioria pode suprimir um acerto isolado.')
#18
slide('Grad-CAM · ninguém acertou (caso 1)','ISUP 5 foi classificado como ISUP 0 por todos os membros','Linha superior: limiar ISUP ≥ 1 · linha inferior: limiar ISUP ≥ 5 · mosaico, B1, B7, B6 e oclusão do ensemble.',source='Seção: caso 1 — erro clinicamente grave; figura XAI do caso 1',notes='P(ISUP ≥ 1) = 0,18 (B1), 0,21 (B7), 0,03 (B6); P(ISUP ≥ 5) entre 0,00 e 0,06. Os três membros acendem poucos focos glandulares na coluna esquerda; o recorte mais à esquerda da segunda linha é o que mais sustenta o grau esperado nos três (oclusão em azul escuro). Nenhum dos 36 recortes muda o grau de qualquer membro quando ocluído; a maior queda do grau esperado do ensemble é 0,081 sobre base 0,236 e a maior alta, 0,029. Se houvesse um foco de padrão 5 diluído por tecido benigno, ocluir o benigno elevaria o grau. A hipótese mais compatível é que os focos de alto grau não estão nos 36 recortes selecionados ou não são reconhecidos. Isso não confirma erro de anotação.')
p=ROOT/'figuras/xai/caso1_erro_grave.jpg';im=Image.open(p)
picture(p,.65,2.02,12,2.4,crop=(0,80,im.width,555))
picture(p,.65,4.5,12,2.4,crop=(0,80+475*4,im.width,im.height))
#18a
slide('Grad-CAM · todos acertaram (caso 3)','ISUP 1 foi classificado corretamente pelos três membros','Linha superior: ISUP ≥ 1 (último limiar ativo) · inferior: ISUP ≥ 2 (primeiro inativo).',source='Seção: caso 3 — concordância unânime; figura XAI do caso 3',notes='P(ISUP ≥ 1) = 0,81 (B1), 0,98 (B7), 0,93 (B6); P(ISUP ≥ 2) = 0,25, 0,17, 0,13: longe do ponto de decisão. Os três membros destacam o mesmo recorte no canto superior direito, nos dois limiares, e a oclusão dele é a que mais reduz o grau esperado do ensemble (−0,099). Ainda assim, nenhum dos 36 recortes muda o grau de algum membro: a evidência de Gleason 3 está distribuída em muitos recortes, como mostra a máscara de anotação (lesão extensa e homogênea).')
picture(ROOT/'figuras/xai/caso3_consenso.jpg',.9,2.0,11.5,4.9)
#18b
slide('Grad-CAM · leitura comparada','Os membros olham para as mesmas regiões — no acerto e no erro','Grad-CAM por limiar ordinal e oclusão do ensemble nos dois extremos.',source='Seções: casos 1 e 3; tabela de oclusão',notes='O ponto comum dos dois casos é que a atenção dos três membros coincide, o que é coerente com a baixa diversidade medida pela dupla falha. No acerto unânime isso gera uma decisão robusta; no erro unânime, gera um erro robusto. A diferença não está na regra de agregação, mas na presença de evidência de alto grau nos recortes. Grad-CAM é evidência de atribuição, não validação causal.')
table(['Aspecto','Ninguém acerta · caso 1','Todos acertam · caso 3'],[['Probabilidade','P(≥1): 0,18 · 0,21 · 0,03','P(≥1): 0,81 · 0,98 · 0,93'],['Foco do Grad-CAM','Poucos focos, iguais nos três','Mesmo recorte nos três'],['Recortes que mudam o grau','0 de 36','0 de 36'],['Maior queda de E (mean)','−0,081 · base 0,236','−0,099 · base 1,154'],['Leitura','Alto grau ausente da entrada','Evidência distribuída e estável']],[3.5,4.31,4.31],rowh=.62,sz=16)
banner('Atenção coincidente torna o erro tão estável quanto o acerto: a média não o corrige.',color='red')
#19
slide('Estudo de caso 4 · discordância','Mesma região, probabilidades diferentes no último limiar','B1 e B7 predizem ISUP 4; B6 prediz ISUP 5; a média retorna ISUP 4.',source='Seção: caso 4 — discordância entre modelos; figura XAI do caso 4',notes='O limiar ISUP ≥ 5 tem probabilidades aproximadas de 0,45 na B1, 0,07 na B7 e 0,54 na B6; na média é 0,354. A tese interpreta a discordância como diferença na probabilidade do último limiar, apesar de atenção à mesma região. Isso motiva estudar calibração; o estudo de caso não valida uma estratégia de calibração.')
picture(ROOT/'figuras/xai/caso4_discordancia.jpg',.65,2.25,12,3.1)
banner('A divergência aponta para a calibração do limiar, além da localização da evidência.',y=5.95)
#20
slide('Explicabilidade · análise agregada','A atribuição Grad-CAM se concentrou no tecido','180 lâminas de teste · três membros · cinco limiares ordinais.',source='Figura: atribuição Grad-CAM relativa à área das regiões do mosaico',notes='A razão atribuição/área no tecido ficou entre aproximadamente 1,40 e 1,45. Junções ficaram abaixo de 1; isso não constitui garantia geral de ausência de atalhos. Nenhuma lâmina da amostra tinha posições de padding, por isso esse componente não sustenta inferência. Grad-CAM oferece evidência de atribuição, não validação causal nem diagnóstico clínico.')
picture(ROOT/'figuras/xai/bordas-padding.png',.7,2.1,8,4.5)
bullet(9.05,2.55,3.45,'Tecido','Razão entre atribuição e área: cerca de 1,40–1,45.',h=1.15)
bullet(9.05,4.55,3.45,'Junções','Sem atribuição acima da proporção de área na amostra.',h=1.2)
#21
slide('Comparação com a literatura','Os resultados são competitivos, com protocolos diferentes','A comparação entre trabalhos é contextual, sem estabelecer um ranking único.',source='Tabela: comparação do método com trabalhos recentes',notes='Valores reproduzidos do capítulo de resultados, sem nova revisão bibliográfica. Xiang et al.: 0,931 no conjunto interno e 0,801 na avaliação externa. Kabir et al. usa anotações em nível de pixel e a coorte Radboud. Bhattacharyya 2024 equilibra classes antes da divisão, alterando o cenário de avaliação. PANDA/SICAPv2 e protocolos distintos impedem atribuir as diferenças somente ao método.')
table(['Trabalho / configuração','Kappa reportado','Contexto'],[['Proposto · B1','0,892','PANDA · teste original'],['Proposto · ensemble mean','0,892','PANDA · teste original'],['Xiang et al. (2023)','0,931 / 0,801','Interno / externo'],['Bhattacharyya et al. (2024)','0,881','Classes balanceadas'],['Kabir et al. (2025)','0,921','Radboud e segmentação'],['Bhattacharyya et al. (2026)','0,884','PANDA / SICAPv2']],[5.15,2.45,4.52],rowh=.55,sz=16)
banner('Base, partição, curadoria e protocolo devem acompanhar a leitura de cada valor.')
#22
slide('Comparação entre fases · síntese numérica','O avanço observado não equivale a um efeito isolado','Valores descritivos: preliminar versus teste da campanha principal.',source='Estudo preliminar; tabelas de teste individual e ensemble',notes='O QWK e a accuracy do estudo preliminar não foram obtidos sob o mesmo protocolo da campanha. Descritivamente, B1 menos baseline BCE: +0,066 em QWK e +13,9 pontos percentuais em accuracy; B1 menos híbrida preliminar: +0,036 e +6,2 pontos percentuais. Esses deltas não são estimativas causais. As métricas ausentes não foram reconstruídas nem imputadas.')
table(['Métrica','Preliminar\nBCE · B0','Preliminar\nHíbrida · B0','Principal\nB1','Principal\nMean'],[['QWK','0,826','0,856','0,892','0,892'],['Accuracy','0,592','0,669','0,731','0,740'],['Adjacent accuracy','Não reportada','Não reportada','0,945','0,949'],['Macro-precision','Não reportada','Não reportada','0,696','0,702'],['Macro-recall','Não reportada','Não reportada','0,678','0,687'],['Macro-F1','Não reportada','Não reportada','0,683','0,693']],[3.0,2.28,2.28,2.28,2.28],rowh=.49,sz=15)
banner('A campanha mudou arquitetura, hiperparâmetros e protocolo; não há contraste causal entre fases.')
#24
slide('Síntese dos resultados','O que a campanha confirmou — e o que revisou','Do estudo com uma arquitetura à avaliação de 24 arquiteturas.',source='Síntese do capítulo 5 · Comparação com o estudo preliminar',notes='Encerrar com as decisões apoiadas pelos resultados: remoção moderada, EfficientNet-B1 como melhor individual pontual, RGB e resolução nativa, média como agregação simples sem ganho demonstrado em QWK. Diferenciar codificação ordinal do termo de distância na perda. O estudo de caso grave mostra que selecionar evidência representativa da lâmina permanece uma limitação.')
bullet(.8,2.15,5.7,'Permaneceu','Filtragem moderada, análise ordinal dos erros e preferência por RGB em resolução nativa.',h=1.0)
bullet(6.95,2.15,5.6,'Foi ampliado','Cinco famílias, seis métricas e exame dos modos de falha por explicabilidade.',h=1.0)
bullet(.8,4.25,5.7,'Foi relativizado','Termo ordinal não foi universal; nem intra nem inter mostraram ganho de QWK sobre a B1.',h=1.0)
bullet(6.95,4.25,5.6,'Permanece em aberto','Contribuição isolada dos componentes e recuperação de focos de alto grau na entrada.',h=1.0)

# Salva o PowerPoint, prévias e PDF para leitura.
for i,r in enumerate(records,1):r['image'].save(PRE/f'slide-{i:02}.png')
prs.save(OUT/'Resultados_comparacao_estudo_preliminar.pptx')
records[0]['image'].save(OUT/'Resultados_comparacao_estudo_preliminar.pdf','PDF',resolution=SCALE,save_all=True,append_images=[r['image'] for r in records[1:]])
with (OUT/'Notas_da_apresentacao.md').open('w') as f:
 f.write('# Resultados — notas de apresentação\n\n')
 for i,r in enumerate(records,1):f.write(f'## {i:02}. {r["title"]}\n\n{r["notes"]}\n\nFonte na tese: {r["source"]}\n\n')
# Miniaturas para inspeção do conjunto.
thumbw=400;thumbh=225;mont=Image.new('RGB',(thumbw*4,thumbh*math.ceil(len(records)/4)),'white')
for i,r in enumerate(records):mont.paste(r['image'].resize((thumbw,thumbh),Image.LANCZOS),((i%4)*thumbw,(i//4)*thumbh))
mont.save(OUT/'Visao_geral.png')
(OUT/'layout.json').write_text(json.dumps([{'slide':i+1,'title':r['title'],'texts':r['texts']} for i,r in enumerate(records)],ensure_ascii=False,indent=2))
print(f'Criados {len(records)} slides em {OUT}')
