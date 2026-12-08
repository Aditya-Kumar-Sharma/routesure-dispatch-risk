"""Tiny helper to build AND execute notebooks without Jupyter (author-only tool).
Readers do NOT need this file: open the .ipynb in Jupyter / Colab and run it."""
import io, os, sys, json, base64, contextlib, traceback, uuid, warnings, builtins
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
warnings.filterwarnings('ignore')

class NB:
    def __init__(self): self.cells=[]; self.n=0
    def md(self,t): self.cells.append(('markdown',t.strip('\n')))
    def code(self,t): self.cells.append(('code',t.strip('\n')))
    def step(self,title,why,inp,out,src):
        self.n+=1
        self.md(f"### Cell {self.n} — {title}\n\n**Why:** {why}\n\n**Input:** {inp}\n\n**Output to look for:** {out}")
        self.code(src)

def _lines(t): return t.splitlines(keepends=True)

def run(nb,out_path,cwd):
    os.chdir(cwd); ns={'__name__':'__main__'}; count=0; cells=[]; outs=[]
    def display(*objs):
        for o in objs:
            if isinstance(o,pd.DataFrame):
                outs.append({'output_type':'display_data','metadata':{},'data':{'text/html':_lines(o.to_html()),'text/plain':_lines(o.to_string())}})
            else:
                outs.append({'output_type':'display_data','metadata':{},'data':{'text/plain':_lines(str(o))}})
    builtins.display=display; ns['display']=display
    plt.show=lambda *a,**k: None
    for kind,src in nb.cells:
        if kind=='markdown':
            cells.append({'cell_type':'markdown','id':uuid.uuid4().hex[:8],'metadata':{},'source':_lines(src)}); continue
        count+=1; outs.clear(); buf=io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile(src,f'<cell {count}>','exec'),ns)
        except Exception:
            print(buf.getvalue()); print('FAILED CELL:\n',src[:1800]); traceback.print_exc(); sys.exit(1)
        o=[]
        if buf.getvalue(): o.append({'output_type':'stream','name':'stdout','text':_lines(buf.getvalue())})
        o+=[dict(x) for x in outs]
        for num in plt.get_fignums():
            fig=plt.figure(num); b=io.BytesIO(); fig.savefig(b,format='png',dpi=100,bbox_inches='tight')
            o.append({'output_type':'display_data','metadata':{},'data':{'image/png':base64.b64encode(b.getvalue()).decode(),'text/plain':['<Figure>']}})
        plt.close('all')
        cells.append({'cell_type':'code','id':uuid.uuid4().hex[:8],'metadata':{},'execution_count':count,'source':_lines(src),'outputs':o})
    nbk={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.12'}},'nbformat':4,'nbformat_minor':5}
    with open(out_path,'w') as f: json.dump(nbk,f,indent=1)
    print('saved',out_path,'cells',len(cells))
