#!/usr/bin/env python3
"""Invalidate local Swift ABI consumers while keeping dependencies and producer builds."""
import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

def fingerprint(paths, extra=''):
    digest = hashlib.sha256(extra.encode())
    for path in sorted(paths):
        digest.update(str(path).encode()); digest.update(b'\0'); digest.update(path.read_bytes())
    return digest.hexdigest()


def package_graph(root):
    """Read SwiftPM's declared edges; cache manifest evaluation between iterations."""
    manifests = [root / 'Package.swift', root / 'Packages/ArsenalWire/Package.swift']
    sdk_manifest = root / 'Packages/swift-sdk/Package.swift'
    if sdk_manifest.exists(): manifests.append(sdk_manifest)
    swift = Path('/Library/Developer/CommandLineTools/usr/bin/swift')
    manifest_key = fingerprint(manifests, str(swift.stat().st_mtime_ns))
    receipt = root / '.build/arsenal-target-graph.json'
    try:
        cached = json.loads(receipt.read_text())
        if cached['key'] == manifest_key and 'package_name' in cached: return cached
    except (OSError, ValueError, KeyError): pass
    environment = {**os.environ, 'DEVELOPER_DIR': '/Library/Developer/CommandLineTools'}
    package = json.loads(subprocess.check_output(
        ['/Library/Developer/CommandLineTools/usr/bin/swift', 'package', '--package-path', str(root), 'dump-package'],
        env=environment, text=True, timeout=30))
    graph = {target['name']: [] for target in package['targets']}
    folders = {}
    tests = []
    for name, folder in [('ArsenalWire', 'Packages/ArsenalWire/Sources/ArsenalWire'), ('MCP', 'Packages/swift-sdk/Sources/MCP')]:
        if (root / folder).exists(): graph[name] = []; folders[name] = folder
    for target in package['targets']:
        name = target['name']
        folders[name] = target.get('path') or ('Tests/' if target['type'] == 'test' else 'Sources/') + name
        if target['type'] == 'test': tests.append(name)
        for dependency in target.get('dependencies', []):
            dependency_name = next(iter(dependency.values()))[0]
            if dependency_name in graph: graph[name].append(dependency_name)
    graph['ArsenalPackageTests'] = tests
    cached = {'key': manifest_key, 'dependencies': graph, 'folders': folders, 'tests': tests, 'package_name': package['name']}
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(json.dumps(cached, sort_keys=True) + '\n')
    return cached


def snapshot(root, metadata=None):
    metadata = metadata or package_graph(root)
    state = {'manifest': metadata['key']}
    for target, folder in metadata['folders'].items():
        folder = root / folder
        if folder.exists(): state[target] = fingerprint(folder.rglob('*.swift'))
    return state


def consumers(changed, dependencies):
    affected = set(changed)
    while True:
        added = {name for name, deps in dependencies.items() if affected.intersection(deps)} - affected
        if not added: break
        affected.update(added)
    # Producers retain incremental Swift dependency data. Any producer which is also a consumer must rebuild.
    return affected - set(changed) | {name for name in changed if any(dep in affected for dep in dependencies[name])}


def outputs(scratch, configuration):
    return [output for output in scratch.glob('*/' + configuration) if not output.is_symlink()]


def modules(scratch, configuration, targets):
    """Each local target's compiled interface (.swiftmodule) hash, for the targets that have one."""
    state = {}
    for output in outputs(scratch, configuration):
        for target in targets:
            module = output / 'Modules' / (target.replace('-', '_') + '.swiftmodule')
            if module.is_file(): state[target] = hashlib.sha256(module.read_bytes()).hexdigest()
    return state


def invalidate(scratch, configuration, targets):
    """Remove the targets' compiled objects and modules so SwiftPM recompiles every file of each. Returns files removed."""
    removed = 0
    # Native SwiftPM output names replace executable hyphens with underscores for the module only.
    for output in outputs(scratch, configuration):
        for target in targets:
            build = output / (target.replace('-', '_') + '.build')
            if build.is_dir():
                # SwiftPM's cached plan references its output-file map: preserve metadata, remove only compiled artifacts.
                for file in build.rglob('*'):
                    if file.is_file() and file.suffix in ('.o', '.swiftdeps', '.priors'): file.unlink(); removed += 1
            for file in (output / 'Modules').glob(target.replace('-', '_') + '.*'):
                if file.is_file(): file.unlink(); removed += 1
    return removed


def changed_interfaces(previous, current):
    """Targets whose module exists in both states and differs. A module that appears was compiled in this build, after its
    producers; a module that disappeared was invalidated and has nothing compiled against it."""
    return {name for name, digest in current.items() if name in previous and previous[name] != digest}


# Swift's incremental driver misses some cross-module edits: a stored property added to a struct leaves a consumer file
# that reaches the struct only through another type compiled against the old layout (it has crashed with SIGSEGV).
# So every file of every consumer of a changed module is recompiled. "Changed" means the compiled .swiftmodule changed:
# a body-only edit leaves it byte-identical and is left to the driver, which recompiles just that file.
#   prepare  before the build: a manifest change, or a module changed by a build this script did not record (an interrupted
#            or direct `swift build`), invalidates now. --sources also invalidates every consumer of edited sources
#            before the build, for a caller that cannot build twice (scripts/test.sh's `swift test` passthrough).
#   record   after the build: if a module changed, invalidate its consumers and exit 3; the caller builds once more and
#            records again (dev-lib.sh recorded_build).
def prepare(root, scratch, configuration, by_sources=False):
    metadata = package_graph(root)
    dependencies = metadata['dependencies']
    current = snapshot(root, metadata)
    receipt = scratch / ('arsenal-abi-' + configuration + '.json')
    try: previous = json.loads(receipt.read_text())
    except (OSError, ValueError): previous = None
    scratch.mkdir(parents=True, exist_ok=True)
    if previous is None or previous.get('manifest') != current['manifest'] or 'modules' not in previous:
        # On first adoption invalidate local outputs too: an existing vanilla Swift build has no receipt.
        affected = set(dependencies)
    else:
        changed = changed_interfaces(previous['modules'], modules(scratch, configuration, dependencies))
        if by_sources: changed |= {name for name in dependencies if previous['sources'].get(name) != current.get(name)}
        affected = consumers(changed, dependencies) if changed else set()
    pending = {'sources': current, 'rebuilt': sorted(affected)}
    (scratch / ('arsenal-abi-' + configuration + '.pending.json')).write_text(json.dumps(pending, sort_keys=True) + '\n')
    if affected and invalidate(scratch, configuration, affected):
        print('incremental: refreshing ABI consumers: ' + ', '.join(sorted(affected)), flush=True)
    return current


def record(root, scratch, configuration):
    """Returns True when the build is consistent and recorded; False after invalidating consumers of a changed module."""
    receipt = scratch / ('arsenal-abi-' + configuration + '.json')
    pending_path = scratch / ('arsenal-abi-' + configuration + '.pending.json')
    pending = json.loads(pending_path.read_text())
    metadata = package_graph(root)
    if pending['sources'] != snapshot(root, metadata):
        receipt.unlink(missing_ok=True)
        pending_path.unlink(missing_ok=True)
        raise RuntimeError('Sources changed during compilation; rebuild before using these outputs')
    dependencies = metadata['dependencies']
    current = modules(scratch, configuration, dependencies)
    try: previous = json.loads(receipt.read_text())['modules']
    except (OSError, ValueError, KeyError): previous = {}
    # Consumers already invalidated for this build were recompiled after their producers.
    stale = consumers(changed_interfaces(previous, current), dependencies) - set(pending['rebuilt'])
    if stale and invalidate(scratch, configuration, stale):
        print('incremental: an interface changed; invalidated its consumers for the next build: ' + ', '.join(sorted(stale)), flush=True)
        pending['rebuilt'] = sorted(stale | set(pending['rebuilt']))
        pending_path.write_text(json.dumps(pending, sort_keys=True) + '\n')
        return False
    receipt.write_text(json.dumps({'manifest': pending['sources']['manifest'], 'sources': pending['sources'], 'modules': current}, sort_keys=True) + '\n')
    pending_path.unlink()
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=['prepare', 'record'])
    parser.add_argument('scratch', type=Path)
    parser.add_argument('configuration')
    parser.add_argument('--sources', action='store_true', help='prepare: also invalidate consumers of edited sources')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    if args.operation == 'prepare': prepare(root, args.scratch, args.configuration, by_sources=args.sources)
    else:
        try:
            if not record(root, args.scratch, args.configuration): parser.exit(3)
        except (OSError, ValueError, KeyError, RuntimeError) as error: parser.exit(1, 'incremental: ' + str(error) + '\n')


if __name__ == '__main__': main()
