import sys,json,subprocess,os
from pathlib import Path as P
def main(mode):
    if mode.startswith("verify-"):
        import verify
        return verify.run(mode)
    if mode in ('scan','probe'):
        import scan
        scan.run(mode)
    elif mode=='counters':
        subprocess.run(['bash','scripts/ncu.sh'],check=True)
    elif mode in ('select','offline'):
        import analysis
        analysis.run(mode)
    else:raise ValueError(mode)
if __name__=='__main__':main(sys.argv[1])
