import sys,nbformat
for n in sys.argv[1:]:
    print("#####",n)
    for c in nbformat.read(n+".ipynb",4).cells:
        for o in c.get("outputs",[]):
            t=o.get("text") or "\n".join(o.get("traceback",[])) or str({k:v for k,v in o.get("data",{}).items() if k=="text/plain"}); print(f"[{c.execution_count}]",t)
