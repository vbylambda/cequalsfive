import subprocess, sys, os

H = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(H, 'mesh'), exist_ok=True)
for s in ('people', 'cars', 'street', 'trees', 'scenes'):
    subprocess.run([sys.executable, s + '.py'], cwd=os.path.join(H, 'models'), check=True)
