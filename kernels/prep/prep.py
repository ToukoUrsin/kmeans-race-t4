# Build Track A and Track B exactly as the organiser's 01_prepare_data.ipynb does (kit prepare_data.py),
# Track A on GPU1 and Track B on GPU0 in parallel. Output: /kaggle/working/track_a, track_b.
import glob, os, subprocess, sys, time
KIT = os.path.dirname(sorted(glob.glob("/kaggle/input/**/harness.py", recursive=True))[0])
SRC = sorted(glob.glob("/kaggle/input/**/base.fbin", recursive=True))
print("KIT", KIT, "SRC", SRC, flush=True)
subprocess.run(["nvidia-smi"])
def launch(gpu, args, log):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    return subprocess.Popen([sys.executable, f"{KIT}/prepare_data.py", "--src", SRC[0]] + args,
                            env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT)
t0 = time.time()
pa = launch(1, "--max-rows 1000000 --name track_a --n-test 50000 --k 16384 --out /kaggle/working/track_a".split(), "/kaggle/working/prep_a.log")
pb = launch(0, "--max-rows 10000000 --name track_b --n-test 100000 --k 65536 --out /kaggle/working/track_b".split(), "/kaggle/working/prep_b.log")
while pa.poll() is None or pb.poll() is None:
    time.sleep(60)
    print(f"{time.time()-t0:.0f}s a={pa.poll()} b={pb.poll()}", flush=True)
    for lg in ("/kaggle/working/prep_a.log", "/kaggle/working/prep_b.log"):
        print(lg, open(lg).read()[-600:], flush=True)
print("done", pa.returncode, pb.returncode, flush=True)
