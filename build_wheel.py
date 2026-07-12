import subprocess
import sys
import os
import shutil

src_dir = r'e:\HWX\FPGA-SNN\spikingjelly2onnx\spiking_mlir_main\spiking_mlir'
spk_python = r'C:\Users\79343\.conda\envs\spk\python.exe'

os.chdir(src_dir)

for d in ['dist', 'build', 'src/spiking_mlir.egg-info']:
    if os.path.exists(d):
        shutil.rmtree(d)
        print(f'Removed {d}')

result = subprocess.run(
    [spk_python, '-c', 'from setuptools import setup; setup()', 'bdist_wheel', '--dist-dir', 'dist'],
    capture_output=True,
    text=True
)

print(result.stdout)
if result.stderr:
    print('STDERR:', result.stderr[:500])

if result.returncode == 0 and os.path.exists('dist'):
    wheels = [f for f in os.listdir('dist') if f.endswith('.whl')]
    if wheels:
        print(f'\nBuild successful: {wheels[0]}')
    else:
        print('\nBuild failed: no wheel file created')
else:
    print(f'\nBuild failed with return code: {result.returncode}')