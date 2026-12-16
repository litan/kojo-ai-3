#!/usr/bin/env python3
"""Compile and verify booklet support using local dependencies, without downloads."""
from pathlib import Path
import argparse
import os
import subprocess
import sys
import glob
from zipfile import ZipFile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--scala-home', type=Path, required=True, help='Scala 2.13 installation')
parser.add_argument('--java', default='java', help='Java executable (JDK 17 recommended)')
parser.add_argument('--dependency-dir', type=Path, default=Path('dist'), help='Directory containing runtime JARs')
parser.add_argument('--test-classpath', help='Resolved ScalaTest classpath; defaults to the sbt Test / externalDependencyClasspath export')
kojo = parser.add_mutually_exclusive_group()
kojo.add_argument('--kojo-project', type=Path, help='Current Kojo checkout with an sbt-exported runtime dependency classpath')
kojo.add_argument('--kojo-classpath', help='Explicit Kojo classpath; every Scala runtime JAR must match --scala-home')
parser.add_argument('--native', action='store_true', help='Run native checks using locally prepared example assets')
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
os.chdir(root)
output = root / 'target/companion-checks'
output.mkdir(parents=True, exist_ok=True)
cp = str(output) + os.pathsep + str(args.dependency_dir.resolve() / '*')
compiler_cp = str(args.scala_home.resolve() / 'lib/*')
test_export = root / 'target/streams/test/externalDependencyClasspath/_global/streams/export'
test_dependencies = args.test_classpath
if test_dependencies is None:
    if not test_export.is_file():
        parser.error('Missing test dependency export; run sbt test first, or pass --test-classpath with locally resolved ScalaTest dependencies')
    test_dependencies = test_export.read_text().strip()
test_cp = cp + os.pathsep + test_dependencies
if not any('scalatest' in entry for entry in test_dependencies.split(os.pathsep)):
    parser.error('Test classpath has no ScalaTest dependencies; run sbt test first, or pass --test-classpath')
kojo_cp = args.kojo_classpath
if args.kojo_project:
    checkout = args.kojo_project.resolve()
    export = checkout / 'target/streams/runtime/dependencyClasspath/_global/streams/export'
    if not export.is_file():
        parser.error(f'Missing Kojo dependency export: {export}; compile the Kojo checkout with sbt first')
    kojo_cp = export.read_text().strip()
    if not (checkout / 'target/scala-2.13/classes').is_dir():
        parser.error('Compile the current Kojo checkout before checking its scripts')

def scala_version(jar):
    with ZipFile(jar) as archive:
        for resource in ('library.properties', 'compiler.properties', 'reflect.properties'):
            if resource in archive.namelist():
                return next(line.split('=', 1)[1] for line in archive.read(resource).decode().splitlines()
                            if line.startswith('version.number='))
    return None

expected_scala = scala_version(args.scala_home.resolve() / 'lib/scala-library.jar')
for entry in (test_cp + os.pathsep + (kojo_cp or '') + os.pathsep + compiler_cp).split(os.pathsep):
    for filename in glob.glob(entry):
        path = Path(filename)
        if path.is_file() and path.suffix == '.jar' and path.name.startswith(('scala-library', 'scala-compiler', 'scala-reflect')):
            actual = scala_version(path)
            if actual != expected_scala:
                parser.error(f'Scala version mismatch: {path} is {actual}; compiler runtime is {expected_scala}')
print(f'Checking with Scala {expected_scala}; Kojo classpath uses the selected checkout/export', flush=True)

def run(command, env=None):
    subprocess.run(command, check=True, env=env)

def compile(files, classpath=cp):
    run([args.java, '-cp', compiler_cp, 'scala.tools.nsc.Main', '-usejavacp',
         '-classpath', classpath, '-d', str(output), *map(str, files)])

compile(sorted((root / 'src/main/scala').rglob('*.scala')))
compile(sorted((root / 'src/test/scala').rglob('*.scala')), test_cp)
run([args.java, '-Djava.awt.headless=true', '-cp', test_cp + os.pathsep + str(root / 'src/test/resources'),
     'org.scalatest.tools.Runner', '-R', str(output), '-w', 'net.kogics.kojo', '-o'])
if kojo_cp:
    run([sys.executable, str(root / 'scripts/check-booklet-scripts.py')])
    script_wrappers = sorted((root / 'target/booklet-scripts').glob('*.scala'))
    lab_count = len(list((root / 'target/booklet-scripts').glob('lab-*.scala')))
    compile(script_wrappers, cp + os.pathsep + kojo_cp)
    print(f'All {lab_count} Kojo lab scripts compiled successfully', flush=True)
if args.native:
    env = dict(os.environ, DJL_OFFLINE='true')
    run([args.java, '-Djava.awt.headless=true', '-cp', cp, 'net.kogics.kojo.CompanionNativeChecks',
         str(root / 'examples/ai-companion')], env)
    if kojo_cp:
        run([args.java, '-Djava.awt.headless=true', '-cp', cp + os.pathsep + kojo_cp,
             'NetlibNativeChecks', str(root / 'examples/ai-companion/models/mnist_data')], env)
