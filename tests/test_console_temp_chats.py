#!/usr/bin/env python3
"""Exercise the real fixture cleanup with a local, failure-injecting WDP double."""
import json
import os
import re
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
CID = "ap-test-owned"
USERS = [{"id": "user-one", "title": "Keep me"}, {"id": "user-two", "title": "Conservar á"}]
INDEX = [USERS[0], {"id": CID, "title": "Fixture"}, USERS[1]]

MOCK = r'''
import json, os, sys
from pathlib import Path
root = Path(os.environ['REMOTE'])
mode = os.environ.get('FAIL_MODE', '')
method, name, out, *upload = sys.argv[1:]
events = root / 'events.jsonl'
with events.open('a') as f:
    f.write(json.dumps([method, name]) + '\n')
prior = [json.loads(l) for l in events.read_text().splitlines()]
if mode == 'transport':
    raise SystemExit(7)
if (mode == 'http' and method == 'GET') or (mode == 'delete500' and method == 'DELETE') or (mode == 'post500' and method == 'POST'):
    Path(out).write_text('portal error')
    print('500', end='')
    raise SystemExit(0)
p = root / name
if method == 'GET':
    if mode == 'concurrent' and name == 'index.json' and prior.count(['GET', name]) == 2:
        data = json.loads(p.read_text()); data.append({'id': 'concurrent-user'})
        p.write_text(json.dumps(data))
    Path(out).write_bytes(p.read_bytes() if p.exists() else b'not found')
    print('200' if p.exists() else '404', end='')
elif method == 'DELETE':
    existed = p.exists()
    if existed and mode != 'delete-lie':
        p.unlink()
    Path(out).write_text('')
    print('200' if existed else '404', end='')
elif method == 'POST':
    if mode != 'post-lie':
        p.write_bytes(Path(upload[0]).read_bytes())
    Path(out).write_text('')
    print('200', end='')
'''


def function(name):
    text = (ROOT / 'scripts/validate-console.sh').read_text()
    start = text.index(name + '() {')
    return text[start:text.index('\n}\n', start) + 3]


class CleanupTests(unittest.TestCase):
    def run_cleanup(self, mode='', index=INDEX, action='cleanup_temp_chats',
                    stop_failure=False, with_exit=False, optimize=None):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            work, remote = base / 'work', base / 'remote'
            work.mkdir(); remote.mkdir()
            if index is not None:
                (remote / 'index.json').write_text(json.dumps(index) if not isinstance(index, str) else index)
            (remote / f'{CID}.json').write_text('fixture')
            (remote / 'user-one.json').write_text('original one')
            (remote / 'user-two.json').write_text('original two')
            (remote / f'kv-{CID}.kv').write_text('fixture snapshot')
            (remote / 'kv-user-one.kv').write_text('user snapshot')
            (work / 'chat-cleanup.pending').write_text(CID + '\n')
            mock = base / 'mock.py'; mock.write_text(MOCK)
            env = dict(os.environ, TMPDIR_LOCAL=str(work), REMOTE=str(remote), MOCK=str(mock),
                       SCRIPT_DIR=str(ROOT / 'scripts'), FAIL_MODE=mode, STOP_FAIL=str(int(stop_failure)))
            # Avoid inheriting an operator's recovery-journal override in tests.
            env.pop('XLLAMA_CHAT_JOURNAL', None)
            if optimize is not None:
                env['PYTHONOPTIMIZE'] = str(optimize)
            setup = r'''
set -euo pipefail
source "$SCRIPT_DIR/console-temp-chats.sh"
source "$SCRIPT_DIR/console-localstate-restore.sh"
stop_app() {
    printf 'stop\n' >>"$REMOTE/stops"
    [[ "$STOP_FAIL" == 0 ]]
}
_chat_request() { python3 "$MOCK" "$@"; }
_kv_request() { python3 "$MOCK" "$1" "kv-$2" "${@:3}"; }
'''
            if with_exit:
                setup += '\nVAE_RESTORE_PENDING=0\n' + function('console_exit')
                setup += '\ntrap \'console_exit "$?"\' EXIT\ntrap \'exit 143\' TERM\n'
            result = subprocess.run(['bash', '-c', setup + '\n' + action], env=env,
                                    capture_output=True, text=True, timeout=25)
            files = {p.name: p.read_bytes() for p in remote.iterdir()}
            journal = work / 'chat-cleanup.pending'
            pending = journal.read_text() if journal.exists() else ''
            events = [json.loads(l) for l in files.get('events.jsonl', b'').splitlines()]
            return result, files, pending, events, work.exists()

    def assert_user_files(self, files):
        self.assertEqual(files['user-one.json'], b'original one')
        self.assertEqual(files['user-two.json'], b'original two')
        self.assertEqual(files['kv-user-one.kv'], b'user snapshot')

    def test_normal_cleanup_preserves_user_chats_and_index(self):
        result, files, pending, events, _ = self.run_cleanup()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn(CID + '.json', files)
        # The fixture chat's KV snapshot goes with it (#525: a Granite kvsnap
        # run left 120 MB in LocalState\\kv).
        self.assertNotIn(f'kv-{CID}.kv', files)
        self.assertIn(['DELETE', f'kv-{CID}.kv'], events)
        self.assertEqual(json.loads(files['index.json']), USERS)
        self.assertEqual(pending, '')
        self.assert_user_files(files)
        self.assertEqual(events[0], ['GET', 'index.json'])

    def test_early_gate_failure_still_cleans_and_preserves_failure(self):
        action = r'''
SHOTS_DIR="$TMPDIR_LOCAL/shots"
GATES_NO_MIDRUN_SHOTS=""
ring_reset() { :; }
save_fail_shots() { :; }
failed_gate() { return 7; }
''' + function('run_gate') + '\nrun_gate probe failed_gate'
        result, files, pending, _, _ = self.run_cleanup(action=action)
        self.assertEqual(result.returncode, 7)
        self.assertNotIn(CID + '.json', files)
        self.assertEqual(pending, '')

    def test_exit_and_signal_cleanup_preserve_original_status(self):
        for action, status in [('exit 0', 0), ('exit 42', 42), ('kill -TERM $$', 143)]:
            with self.subTest(action=action):
                result, files, pending, _, exists = self.run_cleanup(action=action, with_exit=True)
                self.assertEqual(result.returncode, status, result.stderr)
                self.assertNotIn(CID + '.json', files)
                self.assertEqual(pending, '')
                self.assertFalse(exists)
                self.assert_user_files(files)

    def test_http_transport_and_write_failures_remain_pending(self):
        for mode in ['http', 'transport', 'delete500', 'post500', 'delete-lie', 'post-lie']:
            with self.subTest(mode=mode):
                result, files, pending, _, exists = self.run_cleanup(mode=mode)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(CID, pending)
                self.assertTrue(exists)
                self.assert_user_files(files)

    def test_bad_index_never_becomes_empty_index(self):
        for index in ['not JSON', {'Error': 'denied'}, [1, 2]]:
            with self.subTest(index=index):
                result, files, pending, events, _ = self.run_cleanup(index=index)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(CID, pending)
                self.assertFalse(any(e[0] in ('POST', 'DELETE') for e in events))
                self.assertIn(CID + '.json', files)
                self.assert_user_files(files)

    def test_intervening_index_write_is_not_overwritten(self):
        result, files, pending, events, _ = self.run_cleanup(mode='concurrent')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(CID, pending)
        self.assertFalse(any(e[0] == 'POST' for e in events))
        self.assertEqual(json.loads(files['index.json'])[-1], {'id': 'concurrent-user'})

    def test_stop_failure_makes_no_portal_writes(self):
        result, files, pending, events, _ = self.run_cleanup(stop_failure=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(CID, pending)
        self.assertEqual(events, [])
        self.assertIn(CID + '.json', files)

    def test_failed_exit_retains_recovery_files_and_fails_gate(self):
        result, _, pending, _, exists = self.run_cleanup(mode='http', action='exit 0', with_exit=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn(CID, pending)
        self.assertTrue(exists)
        self.assertIn('recovery files retained', result.stderr)

    def test_transient_failure_can_be_retried(self):
        action = 'cleanup_temp_chats && exit 99\nexport FAIL_MODE=""\ncleanup_temp_chats'
        result, files, pending, _, _ = self.run_cleanup(mode='http', action=action)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(pending, '')
        self.assertNotIn(CID + '.json', files)

    def test_unregistered_chat_is_never_deleted(self):
        result, files, pending, events, _ = self.run_cleanup(action='remove_chat user-one')
        self.assertEqual(result.returncode, 0)
        self.assertEqual(events, [])
        self.assertIn(CID, pending)
        self.assert_user_files(files)

    def test_missing_index_does_not_create_an_empty_one(self):
        result, files, pending, events, _ = self.run_cleanup(index=None)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(pending, '')
        self.assertNotIn('index.json', files)
        self.assertFalse(any(e[0] == 'POST' for e in events))

    def test_registration_is_unique_and_persisted_from_subshell(self):
        action = r'''
a=$(register_temp_chat ap-probe)
b=$(register_temp_chat ap-probe)
[[ "$a" != "$b" ]]
grep -qxF "$a" "$CHAT_JOURNAL"
grep -qxF "$b" "$CHAT_JOURNAL"
'''
        result, _, pending, events, _ = self.run_cleanup(action=action)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(pending.splitlines()), 3)
        self.assertEqual(events, [])

    def test_fixture_index_read_rejects_errors_before_upload(self):
        for mode, index in [('http', INDEX), ('transport', INDEX), ('', 'not JSON'),
                            ('', {'Error': 'denied'}), ('', [1])]:
            with self.subTest(mode=mode, index=index):
                result, files, _, events, _ = self.run_cleanup(
                    mode=mode, index=index,
                    action='fetch_chat_index "$TMPDIR_LOCAL/injection-index.json"')
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(any(e[0] in ('POST', 'DELETE') for e in events))
                self.assert_user_files(files)

    def test_runtime_checks_survive_optimized_python(self):
        for optimize in (1, 2):
            with self.subTest(optimize=optimize, mode='post-lie'):
                result, _, pending, _, _ = self.run_cleanup(mode='post-lie', optimize=optimize)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(CID, pending)
            for index in ({'Error': 'denied'}, [1]):
                with self.subTest(optimize=optimize, index=index):
                    result, _, _, events, _ = self.run_cleanup(
                        index=index, optimize=optimize,
                        action='fetch_chat_index "$TMPDIR_LOCAL/injection-index.json"')
                    self.assertNotEqual(result.returncode, 0)
                    self.assertFalse(any(e[0] in ('POST', 'DELETE') for e in events))

    def test_missing_fixture_index_is_known_empty_not_error_body(self):
        result, _, _, events, _ = self.run_cleanup(
            index=None,
            action='fetch_chat_index "$TMPDIR_LOCAL/injection-index.json"\ncat "$TMPDIR_LOCAL/injection-index.json"')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, '[]')
        self.assertEqual(events, [['GET', 'index.json']])

    def test_registration_does_not_run_parent_exit_cleanup_in_subshell(self):
        action = r'''
a=$(register_temp_chat ap-probe)
grep -qxF "$a" "$CHAT_JOURNAL"
[[ ! -f "$REMOTE/events.jsonl" ]]
exit 0
'''
        result, files, pending, _, exists = self.run_cleanup(action=action, with_exit=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(pending, '')
        self.assertFalse(exists)
        self.assertNotIn(CID + '.json', files)

    def test_fresh_chat_is_journaled_before_upload_and_cleaned(self):
        # #1095: a gate's fresh conversation must be journaled before it exists
        # on the console, so the cleanup removes it like any injected fixture.
        action = r'''
upload_file() {
    [[ "$2" == chats ]] || return 8
    grep -qxF "${3%.json}" "$CHAT_JOURNAL" || return 9
    cp "$1" "$REMOTE/$3"
    echo "portal noise"
}
fresh=$(new_temp_chat ap-fresh)
[[ "$fresh" == ap-fresh-* ]]
python3 -c 'import json, sys
c = json.load(open(sys.argv[1]))
assert c == {"id": sys.argv[2], "title": "", "messages": []}, c' "$REMOTE/$fresh.json" "$fresh"
cleanup_temp_chats
[[ ! -e "$REMOTE/$fresh.json" ]]
'''
        result, files, pending, _, _ = self.run_cleanup(action=action)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(pending, '')
        self.assertFalse(any(n.startswith('ap-fresh-') for n in files))
        self.assertEqual(json.loads(files['index.json']), USERS)
        self.assert_user_files(files)

    def test_failed_fresh_chat_upload_stays_journaled(self):
        action = r'''
upload_file() { return 1; }
if fresh=$(new_temp_chat ap-fresh); then exit 3; fi
grep -q '^ap-fresh-' "$CHAT_JOURNAL"
'''
        result, _, pending, events, _ = self.run_cleanup(action=action)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('ap-fresh-', pending)
        self.assertEqual(events, [])

    def test_training_exit_cleans_chats_or_keeps_the_journal(self):
        # #1097: validate-console-training.sh has the same journal lifecycle.
        text = (ROOT / 'scripts/validate-console-training.sh').read_text()
        start = text.index('training_exit() {')
        handler = text[start:text.index('\n}\n', start) + 3]
        action = ('PRESERVE_TMPDIR=0\nSETTINGS_SAVED=x\n' + handler +
                  '\ntrap \'training_exit "$?"\' EXIT\nexit 0')
        for mode, status in (('', 0), ('http', 1)):
            with self.subTest(mode=mode or 'ok'):
                result, files, pending, _, exists = self.run_cleanup(mode=mode, action=action)
                self.assertEqual(result.returncode, status, result.stderr)
                self.assert_user_files(files)
                if status == 0:
                    self.assertNotIn(CID + '.json', files)
                    self.assertFalse(exists)
                else:
                    self.assertIn(CID, pending)
                    self.assertTrue(exists)
                    self.assertIn('validate-console.sh cleanup', result.stderr)
                    self.assertIn('XLLAMA_CHAT_JOURNAL=', result.stderr)

    def test_common_exit_keeps_vae_restore_and_cleanup(self):
        action = r'''
VAE_RESTORE_PENDING=1
VAE_CACHE="$TMPDIR_LOCAL/vae-cache"
upload_file() { printf '%s\n' "$*" >"$REMOTE/vae-restored"; }
exit 0
'''
        result, files, pending, _, _ = self.run_cleanup(action=action, with_exit=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(pending, '')
        self.assertIn(b'full_vae.onnx', files['vae-restored'])
        self.assertNotIn(CID + '.json', files)

    def test_failed_vae_restore_retry_hint_mentions_provision(self):
        action = r'''
VAE_RESTORE_PENDING=1
VAE_CACHE="$TMPDIR_LOCAL/vae-cache"
mkdir -p "$VAE_CACHE"
printf 'full' >"$VAE_CACHE/full_vae.onnx"
upload_file() { return 1; }
exit 0
'''
        result, files, pending, _, exists = self.run_cleanup(action=action, with_exit=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(pending, '')
        self.assertTrue(exists)
        self.assertIn('provision-models.sh sd-turbo-fp16', result.stderr)
        self.assertIn('re-upload', result.stderr)
        self.assertIn('full_vae.onnx', result.stderr)
        self.assertNotIn(CID + '.json', files)

    def test_successful_cleanup_retry_removes_original_recovery_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            work, remote, original = base / 'work', base / 'remote', base / 'original'
            work.mkdir()
            remote.mkdir()
            original.mkdir()
            (remote / 'index.json').write_text(json.dumps(INDEX))
            (remote / f'{CID}.json').write_text('fixture')
            (remote / 'user-one.json').write_text('original one')
            (remote / 'user-two.json').write_text('original two')
            journal = original / 'chat-cleanup.pending'
            journal.write_text(CID + '\n')
            (original / '.xllama-console-recovery').write_text('1\n')
            mock = base / 'mock.py'
            mock.write_text(MOCK)
            env = dict(os.environ, TMPDIR_LOCAL=str(work), REMOTE=str(remote),
                       MOCK=str(mock), SCRIPT_DIR=str(ROOT / 'scripts'),
                       FAIL_MODE='', STOP_FAIL='0',
                       XLLAMA_CHAT_JOURNAL=str(journal))
            setup = r'''
set -euo pipefail
source "$SCRIPT_DIR/console-temp-chats.sh"
source "$SCRIPT_DIR/console-localstate-restore.sh"
VAE_RESTORE_PENDING=0
stop_app() { :; }
_chat_request() { python3 "$MOCK" "$@"; }
_kv_request() { python3 "$MOCK" "$1" "kv-$2" "${@:3}"; }
''' + function('console_exit') + r'''
trap 'console_exit "$?"' EXIT
cleanup_temp_chats
'''
            result = subprocess.run(['bash', '-c', setup], env=env,
                                    capture_output=True, text=True, timeout=25)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(original.exists(), result.stderr)
            self.assertNotIn(CID + '.json', {p.name for p in remote.iterdir()})
            self.assertEqual(json.loads((remote / 'index.json').read_text()), USERS)

    def test_cleanup_retry_reports_original_dir_without_sentinel(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            work, remote, original = base / 'work', base / 'remote', base / 'original'
            work.mkdir()
            remote.mkdir()
            original.mkdir()
            (remote / 'index.json').write_text(json.dumps(INDEX))
            (remote / f'{CID}.json').write_text('fixture')
            (remote / 'user-one.json').write_text('original one')
            (remote / 'user-two.json').write_text('original two')
            journal = original / 'chat-cleanup.pending'
            journal.write_text(CID + '\n')
            mock = base / 'mock.py'
            mock.write_text(MOCK)
            env = dict(os.environ, TMPDIR_LOCAL=str(work), REMOTE=str(remote),
                       MOCK=str(mock), SCRIPT_DIR=str(ROOT / 'scripts'),
                       FAIL_MODE='', STOP_FAIL='0',
                       XLLAMA_CHAT_JOURNAL=str(journal))
            setup = r'''
set -euo pipefail
source "$SCRIPT_DIR/console-temp-chats.sh"
source "$SCRIPT_DIR/console-localstate-restore.sh"
VAE_RESTORE_PENDING=0
stop_app() { :; }
_chat_request() { python3 "$MOCK" "$@"; }
_kv_request() { python3 "$MOCK" "$1" "kv-$2" "${@:3}"; }
''' + function('console_exit') + r'''
trap 'console_exit "$?"' EXIT
cleanup_temp_chats
'''
            result = subprocess.run(['bash', '-c', setup], env=env,
                                    capture_output=True, text=True, timeout=25)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(original.exists())
            self.assertIn(str(journal), result.stderr)
            self.assertNotIn(CID + '.json', {p.name for p in remote.iterdir()})


class GateChatOwnershipTests(unittest.TestCase):
    """Every conversation a console driver writes is one the cleanup journal owns
    (#1095, #1097)."""

    SCRIPTS = ('scripts/validate-console.sh', 'scripts/validate-console-training.sh',
               'scripts/capture-store-screenshots.sh')
    # An id spliced into a heredoc ("${cid}") or passed to printf ("%s"' "$cid").
    LOAD = re.compile(r'"op":\s*"load_chat",\s*"id":\s*"(?:\$\{(\w+)\}|%s"\}\'\s+"\$\{?(\w+)\}?)')

    @staticmethod
    def sections(text):
        # Split at each function header: a heredoc body can hold a bare `}` line,
        # so the closing brace is not a reliable end. Top-level code before the
        # first function is its own section.
        parts = re.split(r'^(\w+)\(\) \{$', text, flags=re.M)
        return dict(zip(['<top>'] + parts[1::2], parts[0::2]))

    def test_no_driver_lets_the_app_pick_a_chat_id(self):
        # `new_chat` saves a conversation under an id the app picks, which no
        # journal entry names, so the owner's history grows after every run.
        for script in self.SCRIPTS:
            with self.subTest(script=script):
                self.assertNotRegex((ROOT / script).read_text(), r'"op":\s*"new_chat"',
                                    'use new_temp_chat and load_chat instead of new_chat')

    def test_every_loaded_chat_is_journaled_where_it_is_opened(self):
        for script in self.SCRIPTS:
            text = (ROOT / script).read_text()
            loads = 0
            for name, body in self.sections(text).items():
                for m in self.LOAD.finditer(body):
                    var = m.group(1) or m.group(2)
                    loads += 1
                    with self.subTest(script=script, section=name, var=var):
                        self.assertRegex(body, rf'\b{var}=\$\((register_temp_chat|new_temp_chat) ',
                                         f'{name} loads ${{{var}}} without journaling it')
            with self.subTest(script=script):
                self.assertGreater(loads, 0, 'no load_chat found: the scan is out of date')
                self.assertEqual(loads, len(re.findall(r'"op":\s*"load_chat"', text)),
                                 'a load_chat this scan cannot read escapes the check')

    def test_drivers_that_open_chats_clean_them_on_exit(self):
        for script, handler in (('scripts/validate-console-training.sh', 'training_exit'),
                                ('scripts/capture-store-screenshots.sh', 'screenshots_exit'),
                                ('scripts/capture-demo-video.sh', 'demo_exit')):
            with self.subTest(script=script):
                text = (ROOT / script).read_text()
                self.assertIn('source "${SCRIPT_DIR}/console-temp-chats.sh"', text)
                self.assertIn(f"trap '{handler} \"$?\"' EXIT", text)
                self.assertIn('cleanup_temp_chats_or_retain', self.sections(text)[handler])

    def test_captures_leave_the_app_as_found_when_they_stop_early(self):
        # The cleanup stops the app; a capture that fails before it launched the
        # app must not leave a running app stopped.
        for script, handler in (('scripts/capture-store-screenshots.sh', 'screenshots_exit'),
                                ('scripts/capture-demo-video.sh', 'demo_exit')):
            with self.subTest(script=script):
                text = (ROOT / script).read_text()
                body = self.sections(text)[handler]
                self.assertIn('console_app_state_restore', body)
                capture = text.index('console_app_state_capture "$DEPLOY" "$PFN"')
                self.assertLess(capture, text.index('$(new_temp_chat '))


class DemoCaptureChatTests(unittest.TestCase):
    """A demo capture opens only journaled chats (#1101)."""

    DEMOS = sorted((ROOT / 'demo').glob('*.json'))

    def test_demo_scripts_open_only_temp_chats(self):
        self.assertTrue(self.DEMOS)
        for demo in self.DEMOS:
            with self.subTest(demo=demo.name):
                actions = json.loads(demo.read_text())['actions']
                self.assertNotIn('new_chat', [a['op'] for a in actions],
                                 'use {"op": "load_chat", "id": "@temp-chat"}')
                for a in actions:
                    if a['op'] == 'load_chat':
                        self.assertEqual(a.get('id'), '@temp-chat')

    def test_capture_refuses_new_chat_and_binds_every_slot(self):
        text = (ROOT / 'scripts/capture-demo-video.sh').read_text()
        self.assertNotRegex(text, r'"op":\s*"new_chat"')
        self.assertIn('select(.op == "new_chat")', text)
        self.assertIn('new_temp_chat "ap-demo"', text)
        self.assertIn('bind_temp_chats "$DEMO_SCRIPT" "${chat_ids[@]}" >"${WORK}/autopilot.json"', text)

    def bind(self, demo, *ids):
        text = (ROOT / 'scripts/capture-demo-video.sh').read_text()
        start = text.index('bind_temp_chats() {')
        fn = text[start:text.index('\n}\n', start) + 3]
        return subprocess.run(['bash', '-c', fn + '\nbind_temp_chats "$@"', 'bind', str(demo), *ids],
                              capture_output=True, text=True, timeout=25)

    def test_bind_fills_each_slot_in_order(self):
        for demo in self.DEMOS:
            with self.subTest(demo=demo.name):
                n = sum(1 for a in json.loads(demo.read_text())['actions']
                        if a['op'] == 'load_chat' and a.get('id') == '@temp-chat')
                ids = [f'ap-demo-{i}' for i in range(n)]
                result = self.bind(demo, *ids)
                self.assertEqual(result.returncode, 0, result.stderr)
                bound = [a['id'] for a in json.loads(result.stdout)['actions'] if a['op'] == 'load_chat']
                self.assertEqual(bound, ids)
                self.assertNotEqual(self.bind(demo, *ids[1:]).returncode, 0)


class UsageTests(unittest.TestCase):
    def test_header_and_usage_document_cleanup_and_journal(self):
        text = (ROOT / 'scripts/validate-console.sh').read_text()
        header = text.split('set -euo pipefail', 1)[0]
        self.assertIn('cleanup', header)
        self.assertIn('XLLAMA_CHAT_JOURNAL', header)
        usage = function('usage')
        self.assertIn('cleanup', usage)
        self.assertIn('XLLAMA_CHAT_JOURNAL', usage)


class TrainingServeCleanupTests(unittest.TestCase):
    def run_serve(self, stop_fail=False, autopilot_fail=False, skip_upload=False,
                  log_fail=False, autopilot_rc=0):
        """Run the actual serve gate and cleanup against local device fixtures."""
        text = (ROOT / 'scripts/validate-console-training.sh').read_text()
        functions = []
        for name in ('serve_cleanup', 'validate_serve'):
            start = text.index(name + '() {')
            functions.append(text[start:text.index('\n}\n', start) + 3])
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            remote = base / 'remote'
            remote.mkdir()
            (base / 'merged.gguf').write_text('test model')
            (remote / 'manifest.json').write_text('{"models": ["user-model"]}')
            env = dict(os.environ, TMPDIR_LOCAL=tmp, REMOTE=str(remote),
                       STOP_FAIL=str(int(stop_fail)), AP_FAIL=str(int(autopilot_fail)),
                       SKIP_UPLOAD=str(int(skip_upload)), LOG_FAIL=str(int(log_fail)),
                       AP_RC=str(int(autopilot_rc)), REPO_ROOT=str(ROOT))
            setup = r'''
set -euo pipefail
MERGED="$TMPDIR_LOCAL/merged.gguf"
DEPLOY=true
PFN=test-package
PINNED_SETTINGS=''
prepare_merged_q4() { :; }
stop_app() {
    if [[ "$STOP_FAIL" == 1 ]]; then
        echo 'original stop error' >&2
        return 17
    fi
}
upload_file() {
    if [[ "${3:-}" == manifest.json && "$1" != *manifest-saved.json ]]; then
        printf 'fixture override' >"$REMOTE/manifest.json"
    else
        cp "$1" "$REMOTE/${3:-$(basename "$1")}"
    fi
}
delete_file() { rm -f "$REMOTE/$1"; }
fetch_file() { cp "$REMOTE/$1" "$2"; }
new_temp_chat() { echo current; }
run_autopilot() {
    cat >/dev/null
    printf '{"messages":[{"content":"xllama secret XLLAMA-LORA-OK"}]}' >"$REMOTE/current.json"
    printf 'GGUF model loaded via llama.cpp\nsession generate: n=1\n' >"$TMPDIR_LOCAL/current.log"
    [[ "$AP_FAIL" == 0 ]] && echo ok || echo 'error: inference failed'
    return "${AP_RC:-0}"
}
fetch_log() {
    [[ "$LOG_FAIL" == 0 ]] || { echo 'original log error' >&2; return 9; }
    echo "$TMPDIR_LOCAL/current.log"
}
'''
            # Keep the same conditional call as the CLI: errexit is disabled
            # within validate_serve, so cleanup must explicitly affect verdict.
            result = subprocess.run(
                ['bash', '-c', setup + '\n' + '\n'.join(functions) +
                 '\nrc=0\nvalidate_serve || rc=1\nexit "$rc"'],
                env=env, capture_output=True, text=True, timeout=25)
            files = {p.name: p.read_bytes() for p in remote.iterdir()}
            return result, files

    def test_success_requires_cleanup(self):
        result, files = self.run_serve()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('Training serve: PASS', result.stdout)
        for name in ('model.gguf', '.complete', 'provenance.json'):
            self.assertNotIn(name, files)
        # A trained model never goes through the operator's manifest.
        self.assertEqual(files['manifest.json'], b'{"models": ["user-model"]}')
        self.assertIn('trained\\smollm2-lora-merged', result.stdout)

    def test_failed_cleanup_rejects_otherwise_valid_serve(self):
        result, files = self.run_serve(stop_fail=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn('Training serve: PASS', result.stdout)
        self.assertIn('Training serve: FAIL', result.stdout)
        self.assertIn('original stop error', result.stderr)
        for name in ('model.gguf', '.complete', 'provenance.json'):
            self.assertIn(name, result.stderr)
            self.assertIn(name, files)
        provenance = json.loads(files['provenance.json'])
        self.assertEqual(provenance['id'], 'smollm2-lora-merged')
        self.assertEqual(provenance['method'], 'lora_merged')
        self.assertEqual(files['manifest.json'], b'{"models": ["user-model"]}')

    def test_original_gate_failure_is_not_hidden_by_cleanup(self):
        for stop_fail in (False, True):
            with self.subTest(stop_fail=stop_fail):
                result, _ = self.run_serve(stop_fail=stop_fail, autopilot_fail=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('error: inference failed', result.stdout)
                self.assertIn('FAIL: autopilot not ok', result.stdout)
                self.assertNotIn('Training serve: PASS', result.stdout)
                if stop_fail:
                    self.assertIn('original stop error', result.stderr)

    def test_log_failure_remains_failure_even_if_cleanup_fails(self):
        result, _ = self.run_serve(stop_fail=True, log_fail=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('original log error', result.stderr)
        self.assertIn('original stop error', result.stderr)
        self.assertNotIn('Training serve: PASS', result.stdout)

    def test_autopilot_cleanup_failure_fails_serve(self):
        result, _ = self.run_serve(autopilot_rc=1)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Training serve: FAIL', result.stdout)
        self.assertNotIn('Training serve: PASS', result.stdout)
        self.assertIn('settings.json', result.stderr)

    def test_skip_upload_does_not_clean_existing_resources(self):
        result, files = self.run_serve(stop_fail=True, skip_upload=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('Training serve: PASS', result.stdout)
        self.assertNotIn('original stop error', result.stderr)
        self.assertEqual(files['manifest.json'], b'{"models": ["user-model"]}')


class TrainingInappTests(unittest.TestCase):
    FUNCTIONS = ('remote_file_state', 'retention_evidence', 'fetch_samples',
                 'inapp_train_cleanup', 'validate_inapp_train')

    def run_inapp(self, personalized=False, user_samples=True, base_on_console=False,
                  trained_loss=2.0, list_fail=False, stop_fail_after=False,
                  outcome='published', cancel_after=0, legacy=False, old_layout=False,
                  pre_1076=False, user_job=False):
        """Run the actual in-app train gate against a local LocalState tree."""
        text = (ROOT / 'scripts/validate-console-training.sh').read_text()
        functions = []
        for name in self.FUNCTIONS:
            start = text.index(name + '() {')
            functions.append(text[start:text.index('\n}\n', start) + 3])
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            remote = work / 'remote'
            (remote / 'models').mkdir(parents=True)
            (remote / 'manifest.json').write_text('{"models": ["user-model"]}')
            if user_samples:
                (remote / 'training').mkdir()
                (remote / 'training/samples.jsonl').write_text('{"label":"like","user":1}\n')
            if user_job:
                (remote / 'training').mkdir(exist_ok=True)
                (remote / 'training/job.json').write_text('{"name": "users-own-job"}')
            if base_on_console:
                (remote / 'training').mkdir(exist_ok=True)
                (remote / 'training/base-f16.gguf').write_text('console base')
            if personalized:
                where = remote / ('models' if legacy else 'trained') / 'personalized'
                where.mkdir(parents=True)
                (where / 'model.gguf').write_text('user model')
            (work / 'out').mkdir()
            (work / 'out/base-f16.gguf').write_text('host base')
            env = dict(os.environ, TMPDIR_LOCAL=tmp, REMOTE=str(remote),
                       TRAINED=str(trained_loss), LIST_FAIL=str(int(list_fail)),
                       STOP_FAIL_AFTER=str(int(stop_fail_after)), OUTCOME=outcome,
                       INAPP_TRAIN_CANCEL_AFTER=str(cancel_after),
                       OLD_LAYOUT=str(int(old_layout)), PRE_1076=str(int(pre_1076)))
            setup = r"""
set -euo pipefail
OUT="$TMPDIR_LOCAL/out"
PFN=test-package
PINNED_SETTINGS=''
PRESERVE_TMPDIR=0
RETENTION_LIMIT=1.5
rpath() { local d="${1//\\//}"; echo "$REMOTE${d:+/$d}"; }
stop_app() {
    if [[ "$STOP_FAIL_AFTER" == 1 && -f "$TMPDIR_LOCAL/samples-at-train.jsonl" ]]; then
        echo 'original stop error' >&2
        return 17
    fi
}
remote_has_entry() {
    [[ "$LIST_FAIL" == 0 ]] || return 2
    [[ -e "$(rpath "$1")/$2" ]]
}
upload_file() {
    mkdir -p "$(rpath "${2:-}")"
    cp "$1" "$(rpath "${2:-}")/${3:-$(basename "$1")}"
}
delete_file() { rm -f "$(rpath "${2:-}")/$1"; }
fetch_file() { cp "$(rpath "${3:-}")/$1" "$2" 2>/dev/null || true; }
new_temp_chat() { echo ap-train-inapp-test; }
redact_text() { cat; }
redact_json_file() { :; }
run_autopilot() {
    # The trained id the app makes of start_train's name (personalize_target).
    local name id
    name=$(python3 -c 'import json, sys
d = json.load(sys.stdin)
print(next(a.get("name", "") for a in d["actions"] if a["op"] == "start_train"))')
    id=$(python3 -c 'import re, sys
print(re.sub(r"[^a-z0-9._-]+", "-", sys.argv[1].lower()).strip("-._"))' "$name")
    cp "$REMOTE/training/samples.jsonl" "$TMPDIR_LOCAL/samples-at-train.jsonl"
    # StartPersonalizeTrain writes the run's job, as the app does.
    printf '{"name": "%s"}' "$id" >"$REMOTE/training/job.json"
    printf '{"label":"like","run":1}\n' >>"$REMOTE/training/samples.jsonl"
    mkdir -p "$REMOTE/training/out/personalized"
    printf '{"success": true, "wall_seconds": 12.5, "peak_ws_mb": 1200,\n "retention_loss_base": 1.5,\n "retention_loss_trained": %s,\n "error": ""}\n' \
        "$TRAINED" >"$REMOTE/training/out/personalized/result.json"
    printf 'merged' >"$REMOTE/training/out/personalized/merged.gguf"
    printf 'f32 copy' >"$REMOTE/training/out/personalized/train-base-f32.gguf"
    printf 'ok\n' >"$REMOTE/training/result.done"
    printf '{"stage":"export_adapter"}' >"$REMOTE/training/progress.json"
    if [[ "$OUTCOME" == published && "$PRE_1076" == 0 && "$OLD_LAYOUT" == 0 ]]; then
        printf '{"outcome":"%s","message":"m","model":"%s"}' "$OUTCOME" "$id" \
            >"$REMOTE/training/outcome.json"
    else
        printf '{"outcome":"%s","message":"m"}' "$OUTCOME" >"$REMOTE/training/outcome.json"
    fi
    if [[ "$INAPP_TRAIN_CANCEL_AFTER" != 0 ]]; then
        # A stopped run: aborted result, nothing published, the driver reports the timeout.
        printf '{"success": false, "aborted": true, "error": "train: aborted by caller"}\n' \
            >"$REMOTE/training/out/personalized/result.json"
        rm -f "$REMOTE/training/out/personalized/merged.gguf"
        printf 'fail\n' >"$REMOTE/training/result.done"
        if [[ "$OUTCOME" != published ]]; then
            echo 'error: action 6 start_train: timeout'
            return 0
        fi
        # Otherwise fall through: the fixture publishes despite the stop.
    fi
    if [[ "$OLD_LAYOUT" == 1 ]]; then
        # A build before provenance: models\personalized plus a manifest entry.
        mkdir -p "$REMOTE/models/personalized"
        printf 'new model' >"$REMOTE/models/personalized/model.gguf"
        : >"$REMOTE/models/personalized/.complete"
        printf '{"models": ["user-model", "personalized"]}' >"$REMOTE/manifest.json"
    else
        # A build before #1076 published every run as personalized.
        [[ "$PRE_1076" == 1 ]] && id=personalized && name=P
        mkdir -p "$REMOTE/trained/$id"
        printf 'new model' >"$REMOTE/trained/$id/model.gguf"
        printf 'ok' >"$REMOTE/trained/$id/.complete"
        printf '{"schema": 1, "id": "%s", "display": "%s",
          "base": {"id": "", "file": "training/base-f16.gguf", "sha256": "", "source": "hf:x"},
          "method": "partial_ft", "created": "2026-12-01T21:00:00Z", "samples": 1,
          "retention": {"base": 1.5, "trained": 2.0, "limit": 1.5}, "model_bytes": 9}' \
            "$id" "$name" >"$REMOTE/trained/$id/provenance.json"
        rm -f "$REMOTE/training/out/personalized/merged.gguf"
    fi
    printf 'state=ok\n' >"$REMOTE/autopilot-train-status.txt"
    echo ok
}
fetch_log() { : >"$TMPDIR_LOCAL/current.log"; echo "$TMPDIR_LOCAL/current.log"; }
"""
            result = subprocess.run(
                ['bash', '-c', setup + '\n' + '\n'.join(functions) +
                 '\nrc=0\nvalidate_inapp_train || rc=1\nexit "$rc"'],
                env=env, capture_output=True, text=True, timeout=25)
            files = {str(f.relative_to(remote)): f.read_bytes()
                     for f in remote.rglob('*') if f.is_file()}
            at_train = work / 'samples-at-train.jsonl'
            return result, files, at_train.read_bytes() if at_train.exists() else None

    def test_pass_trains_on_its_own_sample_and_leaves_the_console_as_found(self):
        result, files, at_train = self.run_inapp()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('In-app train: PASS', result.stdout)
        self.assertEqual(at_train, b'')
        self.assertEqual(files['training/samples.jsonl'], b'{"label":"like","user":1}\n')
        self.assertEqual(files['manifest.json'], b'{"models": ["user-model"]}')
        self.assertIn("ok: provenance base=- source='hf:x' samples=1", result.stdout)
        self.assertRegex(result.stdout, r'ok: the run published as gate-run-\d+-\d+')
        # The run's own trained model is gone, and nothing else is in trained\.
        self.assertEqual([f for f in files if f.startswith('trained/')], [])
        for gone in ('training/base-f16.gguf', 'training/out/personalized/merged.gguf',
                     'training/out/personalized/train-base-f32.gguf',
                     'training/out/personalized/result.json', 'training/result.done',
                     'training/outcome.json', 'training/progress.json',
                     'training/job.json'):
            self.assertNotIn(gone, files)

    def test_the_users_job_json_goes_back(self):
        # Every in-app run writes training\\job.json; a headless run reads it.
        result, files, _ = self.run_inapp(user_job=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(files['training/job.json'], b'{"name": "users-own-job"}')

    def test_no_user_samples_leaves_none_behind(self):
        result, files, _ = self.run_inapp(user_samples=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn('training/samples.jsonl', files)

    def test_base_already_on_the_console_is_kept(self):
        result, files, _ = self.run_inapp(base_on_console=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(files['training/base-f16.gguf'], b'console base')

    def test_a_users_trained_model_stays(self):
        # #1076: the run publishes its own id, so the user's model is untouched.
        result, files, _ = self.run_inapp(personalized=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(files['trained/personalized/model.gguf'], b'user model')
        self.assertEqual(files['training/samples.jsonl'], b'{"label":"like","user":1}\n')

    def test_a_model_of_the_old_layout_stays_too(self):
        result, files, _ = self.run_inapp(personalized=True, legacy=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(files['models/personalized/model.gguf'], b'user model')

    def test_a_build_that_publishes_into_models_and_the_manifest_fails(self):
        result, _, _ = self.run_inapp(old_layout=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertRegex(result.stdout, r'trained\\gate-run-\d+-\d+\\provenance.json is absent')
        self.assertIn('does not name gate-run-', result.stdout)
        self.assertIn('In-app train: FAIL', result.stdout)

    def test_a_build_that_publishes_every_run_as_personalized_fails(self):
        result, files, _ = self.run_inapp(pre_1076=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('does not name gate-run-', result.stdout)
        self.assertRegex(result.stdout, r'trained\\gate-run-\d+-\d+\\model.gguf is absent')
        self.assertIn('In-app train: FAIL', result.stdout)

    def test_unlisted_console_is_not_read_as_empty(self):
        result, files, at_train = self.run_inapp(list_fail=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('could not list the training folder', result.stdout)
        self.assertIsNone(at_train)
        self.assertEqual(files['training/samples.jsonl'], b'{"label":"like","user":1}\n')

    def test_retention_rise_above_the_limit_fails_and_still_cleans_up(self):
        result, files, _ = self.run_inapp(trained_loss=3.5)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('rose above the limit', result.stdout)
        self.assertIn('In-app train: FAIL', result.stdout)
        self.assertEqual(files['training/samples.jsonl'], b'{"label":"like","user":1}\n')
        self.assertEqual([f for f in files if f.startswith('trained/')], [])

    def test_an_outcome_other_than_published_fails(self):
        result, _, _ = self.run_inapp(outcome='publish_failed')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('does not say published', result.stdout)
        self.assertIn('In-app train: FAIL', result.stdout)

    def test_cancelled_run_passes_only_when_nothing_was_published(self):
        result, files, _ = self.run_inapp(outcome='cancelled', cancel_after=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('In-app train cancel: PASS', result.stdout)
        self.assertEqual(files['training/samples.jsonl'], b'{"label":"like","user":1}\n')
        self.assertEqual(files['manifest.json'], b'{"models": ["user-model"]}')
        self.assertNotIn('training/outcome.json', files)

        # The fixture publishes despite the stop: the gate must say so.
        result, _, _ = self.run_inapp(outcome='published', cancel_after=60)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('In-app train cancel: FAIL', result.stdout)
        self.assertIn('does not say cancelled', result.stdout)
        self.assertIn('after a cancelled run', result.stdout)

    def test_failed_cleanup_rejects_an_otherwise_valid_run(self):
        result, files, _ = self.run_inapp(stop_fail_after=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('original stop error', result.stderr)
        self.assertIn('In-app train: FAIL', result.stdout)
        self.assertNotIn('In-app train: PASS', result.stdout)
        self.assertTrue([f for f in files if re.match(r'trained/gate-run-\d+-\d+/model.gguf', f)])


if __name__ == '__main__':
    unittest.main()

    def test_lying_snapshot_delete_stays_pending(self):
        # The portal reports a DELETE it did not do: the snapshot is checked
        # afterwards, so the chat stays in the journal for a retry.
        result, files, pending, _, _ = self.run_cleanup(mode='delete-lie')
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(pending, CID + '\n')
        self.assertIn(f'kv-{CID}.kv', files)
        self.assert_user_files(files)
