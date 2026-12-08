"""Run the jobs of the registration notebooks on a computer without SLURM.

The notebooks in `registration/2D/` and `registration/3D/` submit one job per section or stack with
`slurm_tools` (https://github.com/BrainImageAnalysis/slurm_tools): `slurm_submit`, `wait_for_jobs` and `killall`.
This module has a class `slurm_tools` with the same three functions. Each job runs as a process on this computer
instead; a fixed number of jobs run at the same time and the others wait in a queue. The notebooks import it when
the command `sbatch` is not found:

    from local_jobs import slurm_tools

A job is the list of shell commands that the notebook builds, for example
    ["POSTTRAFO=... OUT=... fixed_n=... move_n=... bash /path/to/registration/2D/call_regme_gene01_antspy2.sh;"]
The commands run with bash in the folder from which the notebook was started. What a job prints goes to the file
given as `output`, as with SLURM. The `call_*.sh` scripts use `srun` only inside a SLURM job, so the same scripts
run in both cases.

Settings (environment variables, read when the first job is submitted):
    ISH_LOCAL_JOBS      number of jobs that run at the same time. Default: number of CPU cores divided by the
                        `cores` of the first job, at least 1.
    ISH_LOCAL_THREADS   threads for each job (passed to ANTs as ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS).
                        Default: the `cores` of the job.

The arguments `mem`, `partition`, `time` and `nodelist` of `slurm_submit` are accepted and not used.
"""
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor


class slurm_tools:
    _pool = None          # ThreadPoolExecutor, made at the first submit
    _futures = {}         # job id -> Future
    _procs = {}           # job id -> running subprocess
    _outputs = {}         # job id -> log file
    _next_id = 1
    _lock = threading.Lock()

    @staticmethod
    def _run(jobid, script, output, threads):
        """Run the commands of one job with bash; returns the exit code."""
        env = dict(os.environ)
        env.pop('SLURM_JOB_ID', None)     # the call_*.sh scripts then run their commands without srun
        env['ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS'] = str(threads)
        with open(output, 'w') as log:
            proc = subprocess.Popen(['/bin/bash', '-c', script], stdout=log, stderr=subprocess.STDOUT, env=env)
            with slurm_tools._lock:
                slurm_tools._procs[jobid] = proc
            code = proc.wait()
        with slurm_tools._lock:
            slurm_tools._procs.pop(jobid, None)
        return code

    @staticmethod
    def slurm_submit(commands, **kwargs):
        """Queue one job. Returns (job id as a string, True), or ("0", False) if the log folder is missing."""
        output = kwargs.get('output')
        if output is None:
            print("#E: please specify an output file")
            return "0", False
        folder = os.path.dirname(output)
        if len(folder) == 0 or not os.access(folder, os.W_OK):
            print("#E: make sure that " + output + " contains the full file path")
            print("#E: and that you have write permissions")
            return "0", False

        cores = max(1, int(kwargs.get('cores', 2)))
        threads = int(os.environ.get('ISH_LOCAL_THREADS', cores))
        with slurm_tools._lock:
            if slurm_tools._pool is None:
                n_jobs = int(os.environ.get('ISH_LOCAL_JOBS', max(1, (os.cpu_count() or 1) // cores)))
                print(f"local_jobs: no SLURM; up to {n_jobs} jobs run at the same time on this computer")
                slurm_tools._pool = ThreadPoolExecutor(max_workers=n_jobs)
            jobid = slurm_tools._next_id
            slurm_tools._next_id += 1
            slurm_tools._outputs[jobid] = output
            slurm_tools._futures[jobid] = slurm_tools._pool.submit(
                slurm_tools._run, jobid, "\n".join(commands), output, threads)
        return str(jobid), True

    @staticmethod
    def wait_for_jobs(jobids, progress_scale=(0, 1)):
        """Wait until the listed jobs have ended. Raises RuntimeError if a job ended with an error."""
        print("waiting .....")
        futures = {int(j): slurm_tools._futures[int(j)] for j in jobids}
        progress_old = -1
        while True:
            done = sum(f.done() for f in futures.values())
            progress = 1 if len(futures) == 0 else done / len(futures)
            if progress != progress_old:
                progress_old = progress
                print(int(100 * (progress_scale[0] + progress_scale[1] * progress)))
            if done == len(futures):
                break
            time.sleep(1)
        failed = [j for j, f in futures.items() if f.cancelled() or f.exception() is not None or f.result() != 0]
        if failed:
            for j in failed:
                print("#E: job " + str(j) + " failed, see " + slurm_tools._outputs[j])
            raise RuntimeError(str(len(failed)) + " of " + str(len(futures)) + " jobs failed")
        print("done")

    @staticmethod
    def killall(jobids):
        """Cancel the listed jobs that wait in the queue and stop those that run."""
        if len(jobids) == 0:
            print("#W: joblist is empty")
            return
        print("#W: warning, killing jobs")
        for j in jobids:
            future = slurm_tools._futures.get(int(j))
            if future is not None:
                future.cancel()
            with slurm_tools._lock:
                proc = slurm_tools._procs.get(int(j))
            if proc is not None:
                proc.terminate()
