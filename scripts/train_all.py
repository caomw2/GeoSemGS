import os
import time
from concurrent.futures import ThreadPoolExecutor

scenes = [24, 37, 40, 55, 63, 65, 69, 83, 97, 105, 106, 110, 114, 118, 122]
factors = [2] * len(scenes)

excluded_gpus = set([])

dtu_path = "data/dtu_sparse_6view"
output_dir = "checkpoints/dtu_sparse"

dry_run = False

jobs = list(zip(scenes, factors))


def train_scene(gpu, scene, factor):
    cmd = f"OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES={gpu} python train.py -s {dtu_path}/scan{scene} -m {output_dir}/scan{scene} -r 2 --depth_ratio 1 --lambda_dist 1000 --port 13{scene}"
    print(cmd)
    if not dry_run:
        os.system(cmd)

    return True


def worker(gpu, scene, factor):
    print(f"Starting job on GPU {gpu} with scene {scene}\n")
    train_scene(gpu, scene, factor)
    print(f"Finished job on GPU {gpu} with scene {scene}\n")


def dispatch_jobs(jobs, executor):
    future_to_job = {}
    reserved_gpus = set()  # GPUs that are slated for work but may not be active yet

    while jobs or future_to_job:
        all_available_gpus = set([0])
        available_gpus = list(all_available_gpus - reserved_gpus - excluded_gpus)

        # launch new jobs on available GPUs
        while available_gpus and jobs:
            gpu = available_gpus.pop(0)
            job = jobs.pop(0)
            future = executor.submit(worker, gpu, *job)  # Unpacking job as arguments to worker
            future_to_job[future] = (gpu, job)

            reserved_gpus.add(gpu)  # Reserve this GPU until the job starts processing

        # release the GPUs of the finished jobs
        done_futures = [future for future in future_to_job if future.done()]
        for future in done_futures:
            job = future_to_job.pop(future)
            gpu = job[0]  # The GPU is the first element in each job tuple
            reserved_gpus.discard(gpu)
            print(f"Job {job} has finished., rellasing GPU {gpu}")
        time.sleep(5)

    print("All jobs have been processed.")


with ThreadPoolExecutor(max_workers=2) as executor:
    dispatch_jobs(jobs, executor)
