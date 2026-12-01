#!/usr/bin/env python3
"""Incremental build for the Vulkan development harness."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
DEST = Path(os.environ.get('MILLIE_VULKAN_BUILD', str(ROOT / 'build'))).resolve()
OBJECTS = DEST / '.objects'
STATE = DEST / '.build-state'
for directory in (DEST, OBJECTS, STATE):
    directory.mkdir(parents=True, exist_ok=True)
JOBS = int(os.environ.get('MILLIE_VULKAN_BUILD_JOBS', '8'))
if not 1 <= JOBS <= 64:
    raise SystemExit('MILLIE_VULKAN_BUILD_JOBS must be between 1 and 64')
CXX = shlex.split(os.environ.get('CXX', 'g++'))
GLSLC = os.environ['GLSLC']
LIBRARY = str(Path(os.environ['VULKAN_LIBRARY']).resolve())
FLAGS = ['-std=c++17', '-O3', '-pthread', '-ffile-prefix-map=' + str(ROOT) + '=/src/millie-runtime/tools/millie2/vulkan',
         '-I' + os.environ['VULKAN_HEADERS'], '-I' + str(ROOT / '../../../vendor'),
         '-I' + str(ROOT / '../../../examples/gguf-hash/deps')]

def dependencies(depfile):
    text = depfile.read_text().replace('\\\n', ' ')
    return [Path(p) for p in shlex.split(text.split(':', 1)[1])]

def build(command, output, inputs, depfile=None):
    tool = Path(shutil.which(command[0]) or command[0]).resolve()
    signature = hashlib.sha256(json.dumps([command, str(tool), tool.stat().st_mtime_ns]).encode()).hexdigest()
    stamp = STATE / (output.name + '.json')
    original_inputs = list(inputs)
    inputs = list(original_inputs)
    try:
        if depfile:
            inputs += dependencies(depfile)
        if (output.is_file() and json.loads(stamp.read_text())['command'] == signature
                and all(p.stat().st_mtime_ns <= output.stat().st_mtime_ns for p in inputs)):
            return False
    except (OSError, ValueError, KeyError):
        pass
    start = time.time_ns()
    print('Building ' + output.name, flush=True)
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if result.stdout:
        print(result.stdout, end='', flush=True)
    if result.returncode:
        if stamp.exists():
            stamp.unlink()
        raise RuntimeError('Build failed: ' + output.name)
    inputs = original_inputs + (dependencies(depfile) if depfile else [])
    if any(p.stat().st_mtime_ns > start for p in inputs):
        if stamp.exists():
            stamp.unlink()
        raise RuntimeError('A dependency changed during the build; rerun build.sh: ' + output.name)
    stamp.write_text(json.dumps({'command': signature}) + '\n')
    return True

def parallel(jobs):
    with concurrent.futures.ThreadPoolExecutor(max_workers=JOBS) as pool:
        futures = [pool.submit(build, *job) for job in jobs]
        results = [f.result() for f in futures]
    return sum(results)

try:
    jobs = []
    for source in sorted(path for path in ROOT.glob('*.comp') if not path.name.startswith('.')):
        target = 'vulkan1.3' if ('matrix' in source.name or source.name in
                  ('batch_delta_chunk_recurrent.comp', 'attention_scores.comp', 'attention_values.comp', 'attention_scores_half.comp', 'attention_values_half.comp', 'expert_wide.comp', 'expert_compact.comp', 'expert_tensor.comp')) else 'vulkan1.2'
        output = DEST / (source.stem + '.spv')
        dep = STATE / (source.stem + '.spv.d')
        command = [GLSLC, '--target-env=' + target, '-O', '-MD', '-MF', str(dep), str(source), '-o', str(output)]
        jobs.append((command, output, [source], dep))
    sources = sorted(p for p in ROOT.glob('test_*.cpp') if p.name not in ('test_tokenizer.cpp', 'test_session_state_io.cpp')) + [ROOT / 'run_model.cpp']
    sha = (ROOT / '../../../examples/gguf-hash/deps/sha256/sha256.c').resolve()
    for source in sources + [sha]:
        output = OBJECTS / (source.stem + '.o')
        dep = STATE / (source.stem + '.d')
        command = CXX + FLAGS + ['-MMD', '-MF', str(dep), '-c', str(source), '-o', str(output)]
        jobs.append((command, output, [source], dep))
    changed = parallel(jobs)
    links = []
    for source in sources:
        output = DEST / source.stem.replace('_', '-')
        objects = [OBJECTS / (source.stem + '.o')]
        if source.name in ('run_model.cpp', 'test_mtp_model.cpp'):
            objects.append(OBJECTS / 'sha256.o')
        command = CXX + ['-pthread'] + [str(p) for p in objects] + [LIBRARY, '-o', str(output)]
        links.append((command, output, objects + [Path(LIBRARY)]))
    changed += parallel(links)
    print('Build complete: {} updated artifacts; {} compile jobs maximum'.format(changed, JOBS))
except Exception as exc:
    print(str(exc), file=sys.stderr)
    raise SystemExit(1)
