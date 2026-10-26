"""A separate main thread owns pipeline signals; never run it in HTTP threads."""
import sys
from embodiq.pipeline import execute_pipeline

if __name__ == '__main__':
    # The parent cleared any old stop marker under the dispatch lock. Keeping
    # resume=False preserves a new stop request received during process startup.
    gpus = [int(g) for g in sys.argv[2].split(',')]  # one GPU or a comma-separated list
    accept = sys.argv[4:5] == ['accept-code-change']
    sys.exit(execute_pipeline(sys.argv[1], gpus=gpus, wait_seconds=int(sys.argv[3]),
                              accept_code_change=accept))
