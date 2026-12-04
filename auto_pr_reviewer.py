#!/usr/bin/env python3
import subprocess
import json
import os
import yaml
import sys
import re
import requests
# requests replaces an explicit Authorization header with ~/.netrc credentials for
# the same host. Point its netrc lookup at an empty file so the reviewer's token is sent.
import os as _netrc_os
_netrc_os.environ['NETRC'] = _netrc_os.devnull
import time

# Available models for selection
AVAILABLE_MODELS = {
    '1': {
        'name': 'codellama:7b',
        'description': 'Code-specific model (best for code review)',
        'speed': 'Medium',
        'quality': 'Excellent',
        'timeout': 300
    },
    '2': {
        'name': 'deepseek-coder:6.7b',
        'description': 'Code-specific model, alternative to qwen',
        'speed': 'Medium',
        'quality': 'Excellent',
        'timeout': 300
    },
    '3': {
        'name': 'neural-chat:7b',
        'description': 'Lightweight, optimized for conversations (recommended)',
        'speed': 'Very Fast',
        'quality': 'Good',
        'timeout': 150
    },
    '4': {
        'name': 'stable-code:3b',
        'description': 'Ultra-lightweight code model (fastest)',
        'speed': 'Ultra Fast',
        'quality': 'Good',
        'timeout': 120
    },
    '5': {
        'name': 'qwen2.5-coder:7b',
        'description': 'Default model (slowest but detailed)',
        'speed': 'Slow',
        'quality': 'Excellent',
        'timeout': 300
    },
    '6': {
        'name': 'qwen2.5-coder:14b',
        'description': 'Larger Qwen coder model, same family as the default (~9 GB)',
        'speed': 'Slow',
        'quality': 'High',
        'timeout': 1800
    },
    '7': {
        'name': 'deepseek-coder-v2:16b',
        'description': 'DeepSeek Coder V2, mixture of experts (~9 GB, faster than its size)',
        'speed': 'Medium',
        'quality': 'High',
        'timeout': 1800
    }
}

def load_config():
    """Load configuration from config.yml with proper error handling"""
    try:
        with open('config.yml', 'r') as f:
            config = yaml.safe_load(f)
            if not config:
                print("⚠️  config.yml is empty - using defaults")
                return {}
            return config
    except FileNotFoundError:
        print("❌ config.yml not found!")
        print("   Please copy config.example.yml to config.yml and configure it")
        sys.exit(1)
    except yaml.YAMLError as e:
        print(f"❌ Invalid YAML in config.yml: {e}")
        print("   Check your YAML syntax at https://www.yamllint.com/")
        sys.exit(1)
    except PermissionError:
        print("❌ Permission denied reading config.yml")
        print("   Check file permissions: chmod 644 config.yml")
        sys.exit(1)

# ─── DOCKER OLLAMA FUNCTIONS ──────────────────────────────────────────────────

def check_ollama_container_running():
    """Check if the Ollama Docker container is running"""
    try:
        result = subprocess.run(
            ['docker', 'ps', '--filter', 'name=ollama', '--format', '{{.Status}}'],
            capture_output=True,
            text=True,
            timeout=5
        )
        return result.returncode == 0 and 'Up' in result.stdout
    except FileNotFoundError:
        # Docker is not installed
        return False
    except subprocess.TimeoutExpired:
        # Docker command took too long
        return False
    except Exception as e:
        # Unexpected error (should rarely happen)
        return False

def check_ollama_api_ready():
    """Check if Ollama API is responding"""
    try:
        response = requests.get('http://127.0.0.1:11434/api/tags', timeout=2)
        return response.status_code == 200
    except requests.exceptions.ConnectionError:
        # Ollama API not responding
        return False
    except requests.exceptions.Timeout:
        # Request timed out
        return False
    except requests.exceptions.RequestException:
        # Other request errors
        return False

def start_ollama_via_node():
    """Start Ollama using the Node.js script"""
    print("🔄 Starting Ollama container via ollama-start.js...")

    # Check if the Node script exists in various locations
    script_paths = [
        os.path.join(os.path.dirname(__file__), 'ollama-start.js'),
        './ollama-start.js',
        os.path.expanduser('~/src/coderev/ollama-start.js'),
        os.path.expanduser('~/coderev/ollama-start.js'),
        # Use PROJECT_DIR env var if set (for CI/CD environments)
        os.path.join(os.environ.get('PROJECT_DIR', '.'), 'ollama-start.js')
    ]

    script_path = None
    for path in script_paths:
        if os.path.exists(path):
            script_path = path
            break

    if not script_path:
        print("❌ ollama-start.js not found!")
        print("   Please ensure ollama-start.js is in the current directory")
        return False

    try:
        # Start the Node script in the background with output redirected
        process = subprocess.Popen(
            ['node', script_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True
        )

        # Wait up to 60 seconds for Ollama to be ready
        print("⏳ Waiting for Ollama container to start...")
        for i in range(60):
            time.sleep(1)
            if check_ollama_api_ready():
                print("✅ Ollama container started and API is ready!")
                return True
            if i % 10 == 0 and i > 0:
                print(f"   Still waiting... ({i}s)")

        print("❌ Ollama container failed to start within 60 seconds")
        print("   Check: docker logs ollama")
        return False

    except subprocess.TimeoutExpired as e:
        print(f"❌ Ollama startup timed out: {e}")
        return False
    except OSError as e:
        print(f"❌ Failed to start Ollama via Node: {e}")
        return False

def ensure_ollama_running():
    """Ensure Ollama is running (using Docker container)"""

    # First check if the Docker container is already running
    if check_ollama_container_running():
        # Check if API is ready
        if check_ollama_api_ready():
            print("✅ Ollama container is running")
            return True
        else:
            print("⏳ Ollama container running but API not ready yet...")
            # Wait a bit for API to become ready
            for i in range(10):
                time.sleep(1)
                if check_ollama_api_ready():
                    print("✅ Ollama API is now ready!")
                    return True
            print("⚠️  API still not responding, attempting restart...")

    # If container isn't running or API isn't ready, start it
    return start_ollama_via_node()

def pull_model(model_name):
    """Pull a model from Ollama Hub using the Docker container"""
    print(f"\n📥 Pulling model: {model_name}...")
    print(f"   This may take a few minutes (model is ~4-5GB)...\n")

    try:
        subprocess.run(['docker', 'exec', 'ollama', 'ollama', 'pull', model_name], check=True)
        print(f"\n✅ Model {model_name} installed successfully!\n")
        return True
    except subprocess.CalledProcessError:
        print(f"\n❌ Failed to pull {model_name}")
        return False
    except FileNotFoundError:
        print(f"\n❌ Docker not installed or not running!")
        return False

def get_installed_models():
    """Get list of currently installed models from Docker container"""
    try:
        result = subprocess.run(
            ['docker', 'exec', 'ollama', 'ollama', 'list'],
            capture_output=True,
            text=True,
            timeout=10
        )
        if result.returncode == 0:
            # Parse the output (skip header line)
            models = []
            for line in result.stdout.strip().split('\n')[1:]:
                if line.strip():
                    # Extract model name (first field)
                    parts = line.split()
                    if parts:
                        models.append(parts[0])
            return models
    except subprocess.TimeoutExpired:
        print("   ⚠️  Docker command timed out while listing models")
    except FileNotFoundError:
        print("   ⚠️  Docker not found or not in PATH")
    except subprocess.CalledProcessError as e:
        print(f"   ⚠️  Docker error: {e}")
    except Exception as e:
        print(f"   ⚠️  Unexpected error listing models: {e}")
    return []

def select_model_interactive():
    """Prompt user to select a model - shows ALL models and auto-pulls if needed"""
    print("\n" + "=" * 70)
    print("🤖 SELECT CODE REVIEW MODEL")
    print("=" * 70)

    # Make sure Ollama is running before checking models
    if not ensure_ollama_running():
        print("❌ Cannot proceed without Ollama running")
        sys.exit(1)

    # Get installed models
    print("\n📦 Checking installed models...\n")
    installed_names = get_installed_models()

    # Show ALL 5 models with status
    print("Available models:\n")
    for key in sorted(AVAILABLE_MODELS.keys()):
        model = AVAILABLE_MODELS[key]
        status = "✅ INSTALLED" if model['name'] in installed_names else "⬇️  NOT INSTALLED"
        print(f"  {key}️⃣  {model['name']:<25} [{status}]")
        print(f"     {model['description']}")
        print(f"     Speed: {model['speed']} | Quality: {model['quality']}")
        print()

    # Get config default
    config = load_config()
    default_model = config.get('ollama', {}).get('model', 'qwen2.5-coder:7b')
    default_key = None
    for key, model in AVAILABLE_MODELS.items():
        if model['name'] == default_model:
            default_key = key
            break

    if default_key:
        print(f"📌 Default from config: {default_key} ({default_model})\n")

    # Prompt for selection - accept numbers 1-5
    while True:
        prompt = f"Enter model number (1-{len(AVAILABLE_MODELS)}) [{default_key if default_key else '1'}]: "
        choice = input(prompt).strip()

        # Use default if empty input
        if not choice:
            choice = default_key if default_key else '1'

        # Validate it's a valid number
        if choice not in AVAILABLE_MODELS:
            print(f"❌ Invalid! Enter a number between 1-{len(AVAILABLE_MODELS)}\n")
            continue

        selected = AVAILABLE_MODELS[choice]
        model_name = selected['name']

        # Refresh installed list
        installed_names = get_installed_models()

        # Check if model is installed
        if model_name not in installed_names:
            print(f"\n⚠️  Model {model_name} is not installed")
            response = input(f"Do you want to download it now? (y/n) [y]: ").strip().lower()

            if response != 'n':
                if not pull_model(model_name):
                    print("Continuing without this model...\n")
                    continue
                # After pulling, refresh and continue
                installed_names = get_installed_models()
            else:
                print("Skipping this model. Choose another...\n")
                continue

        print(f"✅ Selected: {model_name}")
        print(f"   {selected['description']}")
        print(f"   Timeout: {selected['timeout']}s\n")
        return model_name, selected['timeout']

def setup_ssh_for_service(service, config):
    """Setup SSH for a specific service"""
    if service == 'github':
        ssh_key = config.get('ssh_key') or os.path.expanduser("~/.ssh/id_ed25519_sergio_")
    elif service == 'gitlab':
        ssh_key = config.get('ssh_key') or os.path.expanduser("~/.ssh/id_ed25519_gl")
    else:
        return False

    if os.path.exists(ssh_key):
        os.environ['GIT_SSH_COMMAND'] = f"ssh -i {ssh_key} -o IdentitiesOnly=yes -o StrictHostKeyChecking=no"
        print(f"🔑 Using {service} SSH key: {ssh_key}")
        return True
    else:
        print(f"❌ SSH key not found for {service}: {ssh_key}")
        return False

# ============================================
# DIFF CHUNKING FUNCTIONS
# ============================================

FILE_START_RE = re.compile(r'^(?=diff --git )', re.MULTILINE)
HUNK_START_RE = re.compile(r'^(?=@@ )', re.MULTILINE)


def split_file_diffs(diff):
    """Split a unified diff into one piece per file, each starting with its header.

    The header ("diff --git a/x b/x", the index/mode lines and ---/+++) stays with
    the file's hunks. Splitting on the header line alone, as before, left a file's
    header at the end of one chunk and its changes at the start of the next: the
    model then saw a file with no content ("placeholder") and content with no file.
    """
    pieces = [p for p in FILE_START_RE.split(diff) if p.strip()]
    return pieces or ([diff] if diff.strip() else [])


def file_path_of(file_diff):
    """b/ path from a file diff's header, or None."""
    m = re.match(r'diff --git a/\S+ b/(\S+)', file_diff)
    return m.group(1) if m else None


def split_large_file(file_diff, max_size):
    """Split one file's diff between hunks, repeating the file header in each part.

    A single hunk larger than max_size is split between lines as a last resort.
    Each part says which part of the file it is, so the model knows it does not
    see the whole file.
    """
    if len(file_diff) <= max_size:
        return [file_diff]
    hunks = HUNK_START_RE.split(file_diff)
    header, hunks = hunks[0], [h for h in hunks[1:] if h]
    if not hunks:
        return [file_diff]
    budget = max(max_size - len(header) - 200, 2000)

    groups, current = [], ""
    for hunk in hunks:
        pieces = [hunk]
        if len(hunk) > budget:  # a huge hunk: cut between lines
            pieces, buf = [], ""
            for line in hunk.splitlines(keepends=True):
                if len(buf) + len(line) > budget and buf:
                    pieces.append(buf)
                    buf = ""
                buf += line
            if buf:
                pieces.append(buf)
        for piece in pieces:
            if len(current) + len(piece) > budget and current:
                groups.append(current)
                current = ""
            current += piece
    if current:
        groups.append(current)

    total = len(groups)
    return [header + f"# (part {i} of {total} of this file's changes)\n" + g
            for i, g in enumerate(groups, 1)]


def chunk_diff(diff, max_chunk_size=15000):
    """Split a diff into chunks of at most about max_chunk_size characters.

    Files are never cut apart from their header. Several small files share a
    chunk; a large file gets chunks of its own, split between hunks.
    """
    if len(diff) <= max_chunk_size:
        return [diff]

    chunks, current = [], ""
    for file_diff in split_file_diffs(diff):
        for part in split_large_file(file_diff, max_chunk_size):
            if len(current) + len(part) > max_chunk_size and current:
                chunks.append(current)
                current = ""
            current += part
    if current.strip():
        chunks.append(current)
    return chunks or [diff]


# Definitions worth listing in the PR index, by the shape of the added line.
SYMBOL_PATTERNS = [
    re.compile(r'^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s*([A-Za-z_$][\w$]*)'),
    re.compile(r'^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*[=:]'),
    re.compile(r'^\s*(?:export\s+)?(?:abstract\s+)?(?:class|interface|type|enum)\s+([A-Za-z_$][\w$]*)'),
    re.compile(r'^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\('),
    re.compile(r'^\s*class\s+([A-Za-z_]\w*)'),
    re.compile(r'^([A-Z][A-Z0-9_]{2,})\s*=\s'),                      # Python module constant
    re.compile(r'^\s*(?:function\s+)?([A-Za-z_][\w-]*)\s*\(\)\s*\{'),  # shell function
    re.compile(r"^\s*app\.(?:get|post|put|delete|patch)\(\s*['\"]([^'\"]+)"),  # express route
]


def file_summary(file_diff):
    """Path, status, added/removed line counts and symbols defined by added lines."""
    path = file_path_of(file_diff) or "?"
    status = "modified"
    if re.search(r'^new file mode', file_diff, re.M):
        status = "new"
    elif re.search(r'^deleted file mode', file_diff, re.M):
        status = "deleted"
    elif re.search(r'^rename from', file_diff, re.M):
        status = "renamed"
    added = removed = 0
    symbols = []
    for line in file_diff.splitlines():
        if line.startswith('+++') or line.startswith('---'):
            continue
        if line.startswith('+'):
            added += 1
            body = line[1:]
            indent = len(body) - len(body.lstrip(' \t'))
            # Top-level definitions only (locals are noise); methods of a Python
            # class (indent 4) and route registrations count too.
            if indent > 0 and not (indent <= 4 and re.match(r'\s*(?:async\s+)?def\s', body)) \
                    and not re.match(r'\s*app\.(?:get|post|put|delete|patch)\(', body):
                continue
            for pat in SYMBOL_PATTERNS:
                m = pat.match(body)
                if m and m.group(1) not in symbols:
                    symbols.append(m.group(1))
                    break
        elif line.startswith('-'):
            removed += 1
    return {"path": path, "status": status, "added": added, "removed": removed, "symbols": symbols}


def build_pr_index(diff, max_chars=6000, max_symbols_per_file=30):
    """A compact list of every file in the PR and what it defines.

    Every chunk gets this, so the model knows what exists in parts it does not
    see: a constant used three files away, a component's real size, a test file.
    """
    lines = []
    for file_diff in split_file_diffs(diff):
        f = file_summary(file_diff)
        syms = f["symbols"][:max_symbols_per_file]
        more = len(f["symbols"]) - len(syms)
        line = f"- {f['path']} ({f['status']}, +{f['added']} -{f['removed']})"
        if syms:
            line += ": " + ", ".join(syms) + (f", … {more} more" if more > 0 else "")
        lines.append(line)
    index = "\n".join(lines)
    if len(index) > max_chars:
        index = index[:max_chars].rsplit("\n", 1)[0] + "\n- … (index truncated)"
    return index

# ============================================
# OLLAMA REVIEW FUNCTIONS
# ============================================

def build_review_prompt(diff, repo, pr_number, title, platform='github', chunk_idx=None, total_chunks=None,
                        pr_index=None):
    """Build the review prompt for one chunk (or the whole diff)."""
    part_info = f"(Part {chunk_idx} of {total_chunks}) " if chunk_idx else ""

    context = ""
    if pr_index:
        scope = (f"You are reviewing part {chunk_idx} of {total_chunks} of this pull request. "
                 "The other parts are reviewed separately; you cannot see them."
                 if chunk_idx else "You are reviewing the whole pull request.")
        context = f"""
{scope}

Every file in the pull request, with what its added lines define (including files you cannot see):
{pr_index}

Rules for this review:
- Report only problems you can point to in the diff below. Quote the line for each issue.
- Do not report something as missing, unused, undefined, not exported, not imported, untested or a
  placeholder if the file list above shows it exists. It is probably in a part you cannot see.
- A file whose diff starts from /dev/null is a new file. That is normal.
- A diff shows only a few lines around each change. Do not assume code outside it is missing.
"""

    return f"""You are an expert code reviewer. Please review this code diff and provide constructive feedback.

Repository: {repo}
Platform: {platform}
PR Number: #{pr_number}
Title: {title}
{part_info}
{context}
Diff:
{diff}

Please provide your review in the following format:

## Summary
[Brief summary of the changes]

## Issues Found
[List any issues, bugs, or potential problems, each with the quoted line]

## Suggestions
[Suggestions for improvement]

## Code Quality
[Comments on code quality, style, and best practices]

## Security Concerns
[Any security issues to address]

## Performance Impact
[Any performance implications]

## Verdict
[Exactly one word: APPROVE, COMMENT or REQUEST_CHANGES.
Use REQUEST_CHANGES only for problems that must be fixed before merge —
correctness, security, data loss, or a broken build.
Use COMMENT for style, naming, documentation or optional improvements.
Use APPROVE when you found nothing that needs changing.]
"""


def build_overall_prompt(chunk_reviews, repo, pr_number, title, pr_index):
    """Prompt for the final pass: one checked review from the per-part reviews."""
    findings = []
    for i, review in enumerate(chunk_reviews, 1):
        parts = []
        for heading in ('issues found', 'security concerns', 'verdict'):
            for body in section_bodies(review, heading):
                parts.append(f"### {heading.title()}\n{body}")
        findings.append(f"## Part {i}\n" + ("\n".join(parts) if parts else review[:3000]))
    joined = "\n\n".join(findings)
    if len(joined) > 30000:
        joined = joined[:30000] + "\n… (truncated)"

    return f"""You are the lead reviewer of a pull request that was reviewed in {len(chunk_reviews)} separate parts.
Each part's reviewer saw only its part. Their findings often claim something is missing or unused when it
is actually in another part.

Repository: {repo}
PR Number: #{pr_number}
Title: {title}

Every file in the pull request, with what its added lines define:
{pr_index}

Findings from the parts:
{joined}

Write one review:
- Merge duplicates.
- Drop a finding when the file list shows the thing it says is missing, unused, undefined, not exported,
  not imported, untested or a placeholder.
- Drop vague findings with no concrete line or problem.
- Keep real problems, and say which part raised each one.

Use this format:

## Overall Issues
[The findings that survive, most important first. "None" if nothing survives.]

## Dropped Findings
[One line per dropped finding, with the reason.]

## Overall Verdict
[Exactly one word: APPROVE, COMMENT or REQUEST_CHANGES. REQUEST_CHANGES only if a surviving finding
must be fixed before merge: correctness, security, data loss, or a broken build.]
"""


# The context window the review requests ask for. Ollama otherwise uses its
# server default (OLLAMA_CONTEXT_LENGTH, set by ollama-start.js) and silently
# drops the start of a longer prompt.
DEFAULT_NUM_CTX = 16384
CHARS_PER_TOKEN = 3.2  # code and diffs tokenize densely; err towards more tokens


def ollama_options():
    """Generation options. Ollama reads these only under "options"; a top-level
    "temperature", as sent before, is ignored and the model's default is used."""
    cfg = load_config().get('ollama', {}) if os.path.exists('config.yml') else {}
    return {
        'temperature': float(cfg.get('temperature', 0.2)),
        'num_ctx': int(cfg.get('num_ctx', DEFAULT_NUM_CTX)),
    }


def estimate_tokens(text):
    return int(len(text) / CHARS_PER_TOKEN) + 1


def send_prompt_to_ollama(prompt, model, timeout, label="Sending to Ollama"):
    """Send one prompt; return the response text or None."""
    options = ollama_options()
    tokens = estimate_tokens(prompt)
    if tokens > options['num_ctx'] - 1500:  # leave room for the answer
        print(f"   ⚠️  Prompt is about {tokens} tokens; num_ctx is {options['num_ctx']}. "
              "The start of the prompt may be dropped.")
    print(f"   🤖 {label} ({model}, ~{tokens} tokens)...")
    return _post_generate(prompt, model, timeout, options)


def send_chunk_to_ollama(chunk, repo, pr_number, title, model, timeout, platform, chunk_idx, total_chunks,
                         pr_index=None):
    """Send a single chunk to Ollama for review - extracted helper"""
    prompt = build_review_prompt(
        chunk, repo, pr_number, title, platform,
        chunk_idx + 1 if total_chunks > 1 else None,
        total_chunks if total_chunks > 1 else None,
        pr_index=pr_index,
    )
    return send_prompt_to_ollama(prompt, model, timeout)


def _post_generate(prompt, model, timeout, options):
    try:
        response = requests.post('http://127.0.0.1:11434/api/generate',
                                 json={
                                     'model': model,
                                     'prompt': prompt,
                                     'stream': False,
                                     'options': options,
                                 },
                                 timeout=timeout)

        if response.status_code == 200:
            result = response.json()
            review = result.get('response', '')
            print(f"   ✅ Review received ({len(review)} characters)")
            return review
        else:
            print(f"   ❌ Ollama API error: {response.status_code}")
            return None
    except requests.exceptions.Timeout:
        print(f"   ⏱️  Request timed out ({timeout}s)")
        return None
    except requests.exceptions.ConnectionError:
        print(f"   ❌ Cannot connect to Ollama (http://127.0.0.1:11434)")
        print(f"      Check: docker ps | grep ollama")
        return None
    except requests.exceptions.RequestException as e:
        print(f"   ❌ Network error: {type(e).__name__}")
        return None
    except ValueError as e:
        print(f"   ❌ Invalid response from Ollama: {e}")
        return None
    except Exception as e:
        print(f"   ❌ Unexpected error: {type(e).__name__}: {str(e)[:80]}")
        return None

def combine_chunk_reviews(all_reviews, total_chunks, overall=None):
    """Combine the chunk reviews into one comment, the overall review first."""
    if not all_reviews:
        return None

    if len(all_reviews) == 1:
        return all_reviews[0]

    parts = [f"## Code Review Summary (Analyzed {total_chunks} parts)"]
    if overall:
        parts.append(overall.strip())
        parts.append("<details><summary>Per-part reviews</summary>\n\n"
                     + "\n\n---\n\n".join(all_reviews) + "\n\n</details>")
    else:
        parts.append("\n\n---\n\n".join(all_reviews))
    return "\n\n".join(parts)

def review_with_ollama(diff, repo, pr_number, title, model, timeout, platform='github', fallback_model=None):
    """Send diff to Ollama for review - orchestrator using extracted helpers (Commit 7)"""
    if not diff:
        print("   ⚠️  No diff to review")
        return None

    if not ensure_ollama_running():
        print("   ❌ Ollama not available, skipping review")
        return None

    chunks = chunk_diff(diff, max_chunk_size=15000)
    pr_index = build_pr_index(diff)

    if len(chunks) > 1:
        print(f"   📦 Large diff split into {len(chunks)} chunks (index: {len(pr_index)} chars)")

    all_reviews = []

    for chunk_idx, chunk in enumerate(chunks):
        if len(chunks) > 1:
            print(f"   📝 Processing chunk {chunk_idx + 1}/{len(chunks)}...")

        # DELEGATE TO HELPER
        review = send_chunk_to_ollama(chunk, repo, pr_number, title, model, timeout, platform, chunk_idx, len(chunks),
                                      pr_index=pr_index)

        if review is None:
            if not fallback_model:
                print(f"      💡 Retrying with faster model (neural-chat:7b)...")
                return review_with_ollama(diff, repo, pr_number, title, 'neural-chat:7b', 150, platform, fallback_model='used')
            else:
                print(f"      Tip: Try a faster model or increase timeout")
                return None

        all_reviews.append(review)

    # Final pass: one checked review and one verdict from the per-part reviews.
    overall = None
    if len(all_reviews) > 1:
        overall = send_prompt_to_ollama(
            build_overall_prompt(all_reviews, repo, pr_number, title, pr_index),
            model, timeout, label="Merging the part reviews")
        if overall is None:
            print("   ⚠️  The merge pass failed; posting the part reviews only")

    return combine_chunk_reviews(all_reviews, len(chunks), overall)

# ============================================
# GITHUB FUNCTIONS
# ============================================

def get_github_repos_for_user(username):
    """Get all repos for a GitHub user"""
    repos = []

    try:
        result = subprocess.run(
            ['gh', 'repo', 'list', username, '--limit', '100', '--json', 'name,owner,url,isPrivate'],
            capture_output=True,
            text=True,
            env={**os.environ}
        )
        if result.returncode == 0:
            repo_list = json.loads(result.stdout)
            repos = [f"{repo['owner']['login']}/{repo['name']}" for repo in repo_list]
            print(f"📂 Found {len(repos)} GitHub repos under {username}")
            return repos
    except (subprocess.CalledProcessError, json.JSONDecodeError) as e:
        print(f"Error listing GitHub repos: {e}")

        print(f"⚠️  Error listing GitHub repos: {e}")

    return repos

def get_github_prs_where_reviewer(repo, reviewer_username):
    """Get open GitHub PRs where the bot is a reviewer"""
    prs = []

    try:
        result = subprocess.run(
            ['gh', 'pr', 'list', '--repo', repo, '--state', 'open',
             '--json', 'number,title,headRefName,author,reviewRequests,reviews,url,additions,deletions,body,createdAt'],
            capture_output=True,
            text=True,
            env={**os.environ}
        )
        if result.returncode == 0:
            all_prs = json.loads(result.stdout)
            for pr in all_prs:
                review_requests = pr.get('reviewRequests', [])
                for req in review_requests:
                    if req.get('login') == reviewer_username:
                        prs.append(pr)
                        break
    except (subprocess.CalledProcessError, json.JSONDecodeError) as e:
        print(f"Error: {str(e)[:100]}")

        print(f"   ⚠️  Error: {str(e)[:100]}")

    return prs

def get_github_pr_diff(repo, pr_number):
    """Get the diff for a GitHub PR"""
    try:
        result = subprocess.run(
            ['gh', 'pr', 'diff', '--repo', repo, str(pr_number)],
            capture_output=True,
            text=True,
            env={**os.environ}
        )
        if result.returncode == 0:
            return result.stdout
    except subprocess.CalledProcessError as e:
        print(f"Error: {str(e)[:100]}")

        print(f"   ⚠️  Error: {str(e)[:100]}")

    return None

# Phrases a model uses when a section found nothing worth reporting.
NO_ISSUES_PHRASES = (
    'none',
    'n/a',
    'no issues',
    'no issues found',
    'no issues detected',
    'no significant issues',
    'no major issues',
    'no concerns',
    'nothing to report',
)

VERDICTS = ('APPROVE', 'COMMENT', 'REQUEST_CHANGES')


def section_bodies(review_text, heading):
    """Return the body of every '## <heading>' section in the review.

    A chunked review concatenates one set of sections per chunk, so the same
    heading appears several times. The previous implementation inspected only
    the first occurrence and ignored the rest.
    """
    heading_re = re.compile(
        r'^#{1,4}[ \t]*' + re.escape(heading) + r'[ \t]*:?[ \t]*$',
        re.IGNORECASE | re.MULTILINE,
    )
    any_heading_re = re.compile(r'^#{1,4}[ \t]+\S', re.MULTILINE)

    bodies = []
    for match in heading_re.finditer(review_text):
        nxt = any_heading_re.search(review_text, match.end())
        bodies.append(review_text[match.end():nxt.start() if nxt else len(review_text)].strip())
    return bodies


def reports_no_issues(body):
    """True when a section body amounts to "nothing found".

    Only a short, self-contained disclaimer counts. "No major issues, but
    seven things could be improved" opens with a disclaimer and is not clean.
    """
    cleaned = re.sub(r'^[\s*\-\d.)]+', '', body.strip().lower()).rstrip('. ').strip()
    if not cleaned:
        return True
    return len(cleaned) <= 60 and any(cleaned.startswith(p) for p in NO_ISSUES_PHRASES)


def determine_verdict(review_text):
    """Decide the GitHub review event for a generated review.

    Prefers the model's own '## Verdict' section. Falls back to inspecting the
    'Issues Found' sections, and defaults to COMMENT rather than
    REQUEST_CHANGES: an unparseable review should not block a pull request.
    """
    if not review_text or not review_text.strip():
        return "COMMENT"

    # 0. A merged review's overall verdict decides, when there is one. It was
    #    written after checking every part's findings against the whole PR.
    for body in section_bodies(review_text, 'overall verdict'):
        upper = body.upper()
        for verdict in ('REQUEST_CHANGES', 'COMMENT', 'APPROVE'):
            if re.search(r'\b' + verdict + r'\b', upper):
                return verdict

    # 1. The model's explicit verdict, aggregated across chunks.
    stated = []
    for body in section_bodies(review_text, 'verdict'):
        upper = body.upper()
        for verdict in VERDICTS:
            # REQUEST_CHANGES before APPROVE: "REQUEST_CHANGES" contains
            # neither, but a sentence may mention more than one.
            if re.search(r'\b' + verdict + r'\b', upper):
                stated.append(verdict)
                break

    if stated:
        # One part alone must not block the whole PR: without a merged review,
        # REQUEST_CHANGES needs at least half of the parts (all of them, for one).
        if stated.count('REQUEST_CHANGES') * 2 >= len(stated):
            return 'REQUEST_CHANGES'
        if 'COMMENT' in stated or 'REQUEST_CHANGES' in stated:
            return 'COMMENT'
        return 'APPROVE'

    # 2. No usable verdict section — fall back to the Issues Found sections.
    bodies = section_bodies(review_text, 'issues found')
    if not bodies:
        return "COMMENT"

    if all(reports_no_issues(body) for body in bodies):
        return "APPROVE"

    # Issues were raised, but nothing here establishes that they block a
    # merge. Comment rather than blocking on unclassified findings.
    return "COMMENT"


def github_login_for_token(token):
    """Return the GitHub login that owns this token, or None."""
    try:
        r = requests.get(
            "https://api.github.com/user",
            headers={"Authorization": f"token {token}", "Accept": "application/vnd.github.v3+json"},
            timeout=10,
        )
        if r.status_code == 200:
            return r.json().get("login")
        print(f"   Token check failed: HTTP {r.status_code}")
    except Exception as e:
        print(f"   Token check error: {e}")
    return None


def check_reviewer_identity(config):
    """Print the account that owns the token; return it only if it is the configured reviewer."""
    github_config = config.get('github', {})
    expected = github_config.get('reviewer', 'sergiorev')
    token = github_config.get('reviewer_token')
    if not token:
        print("   No GitHub token in config")
        return None
    actual = github_login_for_token(token)
    if not actual:
        return None
    print(f"   Token belongs to: {actual} (configured reviewer: {expected})")
    if actual.lower() != expected.lower():
        print(f"   REFUSING to post: token is '{actual}', expected '{expected}'")
        return None
    return actual


def submit_github_review_verdict(repo, pr_number, verdict, review_summary="", config=None):
    """Submit formal GitHub review verdict via GitHub API as sergiorev."""
    if verdict not in ["APPROVE", "REQUEST_CHANGES", "COMMENT"]:
        return False

    if not config:
        return False

    github_token = config.get('github', {}).get('reviewer_token')
    if not github_token:
        return False

    # Map verdict to GitHub API event
    event_map = {"APPROVE": "APPROVE", "REQUEST_CHANGES": "REQUEST_CHANGES", "COMMENT": "COMMENT"}
    event = event_map.get(verdict)

    url = f"https://api.github.com/repos/{repo}/pulls/{pr_number}/reviews"
    headers = {
        "Authorization": f"token {github_token}",
        "Accept": "application/vnd.github.v3+json"
    }

    try:
        response = requests.post(
            url,
            json={"event": event, "body": review_summary[:500] if review_summary else ""},
            headers=headers,
            timeout=10
        )

        if response.status_code == 200:
            print(f"   Verdict submitted: {verdict}")
            return True
        else:
            print(f"   Failed to submit verdict: {response.json()}")
            return False
    except Exception as e:
        print(f"   Error submitting verdict: {e}")
        return False


def post_github_review_with_verdict(repo, pr_number, review_text, config):
    """Post review comment AND submit formal verdict."""
    if not review_text:
        return False

    actual_login = check_reviewer_identity(config)
    if not actual_login:
        return False

    max_comment_size = 65000
    if len(review_text) > max_comment_size:
        review_text = review_text[:max_comment_size] + f"\n\n... (truncated, {len(review_text) - max_comment_size} characters omitted)"

    # Step 1: Post the comment
    try:
        github_token = config.get('github', {}).get('reviewer_token')
        if not github_token:
            print(f"   No GitHub token in config")
            return False

        url = f"https://api.github.com/repos/{repo}/issues/{pr_number}/comments"
        headers = {
            "Authorization": f"token {github_token}",
            "Accept": "application/vnd.github.v3+json"
        }

        response = requests.post(url, json={"body": review_text}, headers=headers, timeout=10)
        if response.status_code == 201:
            print(f"   Review comment posted to PR #{pr_number} as {actual_login}")
        else:
            print(f"   Failed: {response.json()}")
            return False
    except Exception as e:
        print(f"   Error: {e}")
        return False

    # Step 2: Determine and submit verdict
    verdict = determine_verdict(review_text)
    submit_github_review_verdict(repo, pr_number, verdict, review_text[:200], config)

    return True


def process_github_prs(model, timeout):
    """Main function to process GitHub PRs"""
    print("\n" + "=" * 70)
    print("🐙 GITHUB PR REVIEW")
    print("=" * 70)

    config = load_config()
    github_config = config.get('github', {})

    if not setup_ssh_for_service('github', github_config):
        print("⚠️  Could not setup GitHub SSH")
        return []

    username = github_config.get('owner', 'NimbusHelmAI')
    reviewer = github_config.get('reviewer', 'sergiorev')

    print(f"👤 Bot user: {reviewer}")
    print(f"📂 Owner: {username}")
    print("")

    repos = get_github_repos_for_user(username)
    if not repos:
        print("❌ No repos found")
        return []

    all_prs = []
    for i, repo in enumerate(repos, 1):
        print(f"[{i}/{len(repos)}] 🔍 Checking {repo}...")
        prs = get_github_prs_where_reviewer(repo, reviewer)
        if prs:
            print(f"   ✅ Found {len(prs)} PR(s)")
            for pr in prs:
                print(f"      • #{pr['number']}: {pr['title']} (by @{pr.get('author', {}).get('login', 'unknown')})")
                print(f"        URL: {pr['url']}")
                print(f"        +{pr.get('additions', 0)} -{pr.get('deletions', 0)} lines")
            all_prs.extend([{'repo': repo, 'pr': pr, 'platform': 'github'} for pr in prs])
        else:
            print(f"   ❌ No PRs found")

    if all_prs:
        print("\n" + "=" * 70)
        print("🤖 REVIEWING PRS WITH OLLAMA")
        print("=" * 70)

        for item in all_prs:
            repo = item['repo']
            pr = item['pr']
            pr_number = pr['number']
            title = pr['title']

            print(f"\n📝 Reviewing PR #{pr_number}: {title}")
            print(f"   Repository: {repo}")

            print(f"   📄 Fetching diff...")
            diff = get_github_pr_diff(repo, pr_number)

            if diff:
                print(f"   ✅ Diff size: {len(diff)} characters")

                review = review_with_ollama(diff, repo, pr_number, title, model, timeout, 'github')

                if review is None:
                    print(f"   ⚠️  Skipping PR #{pr_number} - review generation failed (Ollama issue?)")
                elif review:
                    print(f"\n   📋 Review summary:")
                    summary_lines = review.split('\n')[:5]
                    for line in summary_lines:
                        if line.strip():
                            print(f"      {line}")
                    print(f"      ... (full review in PR comment)")

                    success = post_github_review_with_verdict(repo, pr_number, review, config)
                    if not success:
                        print(f"   ⚠️  Review generated but failed to post to GitHub")
                else:
                    print(f"   ⚠️  Review generated but is empty")
            else:
                print(f"   ❌ Failed to fetch diff - skipping PR #{pr_number}")

    print(f"\n📊 GitHub total: {len(all_prs)} PR(s) found")
    return all_prs

# ============================================
# GITLAB FUNCTIONS
# ============================================

def get_gitlab_mrs_where_reviewer(reviewer_username, gitlab_token):
    """Get open GitLab MRs where the bot is a reviewer across ALL projects"""
    mrs = []
    headers = {'PRIVATE-TOKEN': gitlab_token}

    try:
        # Step 1: Get all projects accessible to this token
        print(f"   📚 Fetching all accessible projects...")
        projects_url = "https://gitlab.com/api/v4/projects"
        projects_params = {
            'membership': 'true',  # Only projects user is member of
            'per_page': 100,
            'order_by': 'name'
        }

        projects_response = requests.get(projects_url, headers=headers, params=projects_params, timeout=10)
        if projects_response.status_code != 200:
            print(f"   ❌ Failed to fetch projects: HTTP {projects_response.status_code}")
            return mrs

        projects = projects_response.json()
        print(f"   📊 Found {len(projects)} projects, checking for open MRs...")

        # Step 2: For each project, fetch open MRs and filter by reviewer
        for project in projects:
            project_id = project['id']
            project_name = project['name']

            try:
                mrs_url = f"https://gitlab.com/api/v4/projects/{project_id}/merge_requests"
                mrs_params = {
                    'state': 'opened',
                    'per_page': 100
                }

                mrs_response = requests.get(mrs_url, headers=headers, params=mrs_params, timeout=10)
                if mrs_response.status_code == 200:
                    project_mrs = mrs_response.json()

                    # Filter by reviewer
                    for mr in project_mrs:
                        reviewers = mr.get('reviewers', [])
                        for reviewer in reviewers:
                            if reviewer.get('username') == reviewer_username:
                                mrs.append(mr)
                                print(f"      ✓ !{mr['iid']}: {mr['title'][:60]}... (project: {project_name})")
                                break

            except requests.exceptions.Timeout:
                print(f"   ⚠️  Timeout fetching MRs from project {project_name}")
            except Exception as e:
                print(f"   ⚠️  Error fetching MRs from project {project_name}: {e}")

    except requests.exceptions.Timeout:
        print(f"   ⚠️  GitLab API timeout - response took too long")
    except requests.exceptions.ConnectionError:
        print(f"   ⚠️  GitLab connection error - check network/VPN")
    except requests.exceptions.RequestException as e:
        print(f"   ❌ GitLab request failed: {e}")

    return mrs

def get_gitlab_mr_diff(project_id, mr_iid, gitlab_token):
    """Get the diff for a GitLab MR"""
    url = f"https://gitlab.com/api/v4/projects/{project_id}/merge_requests/{mr_iid}/diffs"
    headers = {'PRIVATE-TOKEN': gitlab_token}

    try:
        response = requests.get(url, headers=headers)
        if response.status_code == 200:
            diffs = response.json()
            diff_text = ""
            for diff in diffs:
                diff_text += f"diff --git a/{diff.get('old_path')} b/{diff.get('new_path')}\n"
                diff_text += diff.get('diff', '')
                diff_text += "\n"
            return diff_text
    except requests.exceptions.Timeout:
        print(f"   ⚠️  GitLab API timeout - response took too long")
    except requests.exceptions.ConnectionError:
        print(f"   ⚠️  GitLab connection error - check network")
    except requests.exceptions.HTTPError as e:
        print(f"   ⚠️  GitLab API error: {e.response.status_code}")
    except Exception as e:
        print(f"   ⚠️  Unexpected error fetching GitLab diff: {e}")

    return None

def post_gitlab_review_comment(project_id, mr_iid, review_text, gitlab_token):
    """Post review comment to GitLab MR"""
    url = f"https://gitlab.com/api/v4/projects/{project_id}/merge_requests/{mr_iid}/notes"
    headers = {'PRIVATE-TOKEN': gitlab_token}
    data = {'body': review_text}

    try:
        response = requests.post(url, headers=headers, json=data, timeout=10)
        if response.status_code == 201:
            print(f"   ✅ Review comment posted to !{mr_iid}")
            return True
        elif response.status_code == 401:
            print(f"   ❌ GitLab authentication failed - check token")
            return False
        elif response.status_code == 404:
            print(f"   ⚠️  GitLab MR not found (!{mr_iid})")
            return False
        else:
            print(f"   ❌ Failed to post comment: HTTP {response.status_code}")
            return False
    except requests.exceptions.Timeout:
        print(f"   ⚠️  GitLab API timeout while posting comment")
        return False
    except requests.exceptions.ConnectionError:
        print(f"   ⚠️  GitLab connection error while posting comment")
        return False
    except requests.exceptions.RequestException as e:
        print(f"   ❌ Failed to post comment: {e}")
        return False

def process_gitlab_mrs(model, timeout):
    """Main function to process GitLab MRs"""
    print("\n" + "=" * 70)
    print("🦊 GITLAB MR REVIEW")
    print("=" * 70)

    config = load_config()
    gitlab_config = config.get('gitlab', {})

    reviewer = gitlab_config.get('reviewer', 'sergioram')
    token = gitlab_config.get('reviewer_token')

    if not token:
        print("⚠️  No GitLab reviewer_token configured")
        return []

    print(f"👤 Bot user: {reviewer}")
    print("")

    print(f"🔍 Searching all GitLab projects for MRs assigned to {reviewer}...")
    mrs = get_gitlab_mrs_where_reviewer(reviewer, token)

    if mrs:
        print(f"   ✅ Found {len(mrs)} MR(s)")
        for mr in mrs:
            print(f"      • !{mr['iid']}: {mr['title']}")
    else:
        print(f"   ❌ No MRs found")

    if mrs:
        print("\n" + "=" * 70)
        print("🤖 REVIEWING MRS WITH OLLAMA")
        print("=" * 70)

        for mr in mrs:
            mr_iid = mr['iid']
            project_id = mr.get('project_id')
            title = mr['title']

            print(f"\n📝 Reviewing MR !{mr_iid}: {title}")
            print(f"   Project: {project_id}")

            print(f"   📄 Fetching diff...")
            diff = get_gitlab_mr_diff(project_id, mr_iid, token)

            if diff:
                print(f"   ✅ Diff size: {len(diff)} characters")

                review = review_with_ollama(diff, f"project_{project_id}", mr_iid, title, model, timeout, 'gitlab')

                if review is None:
                    print(f"   ⚠️  Skipping MR !{mr_iid} - review generation failed (Ollama issue?)")
                elif review:
                    print(f"\n   📋 Review summary:")
                    summary_lines = review.split('\n')[:5]
                    for line in summary_lines:
                        if line.strip():
                            print(f"      {line}")
                    print(f"      ... (full review in MR comment)")

                    success = post_gitlab_review_comment(project_id, mr_iid, review, token)
                    if not success:
                        print(f"   ⚠️  Review generated but failed to post to GitLab")
                else:
                    print(f"   ⚠️  Review generated but is empty")
            else:
                print(f"   ❌ Failed to fetch diff - skipping MR !{mr_iid}")

    print(f"\n📊 GitLab total: {len(mrs)} MR(s) found")
    return mrs

# ============================================
# MAIN FUNCTION
# ============================================

def main():
    import argparse

    parser = argparse.ArgumentParser(description="Automated multi-platform PR reviewer powered by Ollama.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--github-only", "--gh-only", action="store_true", help="Review GitHub pull requests only")
    group.add_argument("--gitlab-only", "--glab-only", action="store_true", help="Review GitLab merge requests only")
    parser.add_argument("--model", type=str, help="Specify Ollama model to use")
    parser.add_argument("--timeout", type=int, default=300, help="Request timeout in seconds")
    args = parser.parse_args()

    if args.github_only and args.gitlab_only:
        parser.error("Cannot use both --github-only and --gitlab-only")

    review_github = not args.gitlab_only
    review_gitlab = not args.github_only

    print("=" * 70)
    print("🤖 Sergio Bot - Multi-Platform Code Review Automation")
    print("=" * 70)

    # Select model (with auto-pull)
    model, timeout = select_model_interactive()

    # Process GitHub PRs
    github_prs = process_github_prs(model, timeout) if review_github else []

    # Process GitLab MRs
    gitlab_mrs = process_gitlab_mrs(model, timeout) if review_gitlab else []

    # Summary
    print("\n" + "=" * 70)
    print("📊 SUMMARY")
    print("=" * 70)
    print(f"🤖 Model used: {model} (timeout: {timeout}s)")
    print(f"🐙 GitHub: {len(github_prs)} PR(s) found")
    print(f"🦊 GitLab: {len(gitlab_mrs)} MR(s) found")
    print(f"📦 Total: {len(github_prs) + len(gitlab_mrs)} items to review")
    print("=" * 70)

if __name__ == "__main__":
    main()
