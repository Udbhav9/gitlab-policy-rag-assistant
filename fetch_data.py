import os
import json
import urllib.request
import urllib.parse

GITLAB_API_TREE = "https://gitlab.com/api/v4/projects/gitlab-com%2Fcontent-sites%2Fhandbook/repository/tree"
GITLAB_RAW_BASE = "https://gitlab.com/gitlab-com/content-sites/handbook/-/raw/main/"

# Department -> list of Handbook directory paths to scan
DEPARTMENT_DIRS = {
    "HR & Leave": [
        "content/handbook/people-group/paid-time-off",
        "content/handbook/total-rewards/benefits/general-and-entity-benefits",
    ],
    "Expenses": [
        "content/handbook/finance",
        "content/handbook/finance/procurement",
    ],
    "IT & Security": [
        "content/handbook/security",
        "content/handbook/legal",
    ],
    "Onboarding": [
        "content/handbook/people-group/general-onboarding",
        "content/handbook/business-technology/team-member-enablement/onboarding-access-requests",
    ],
}

# Target keywords so we only pull high-signal policy files (max 4 per department)
TARGET_KEYWORDS = (
    "paid-time-off", "taking-time-off", "public-holidays", "parental", "relocation",
    "expense", "office-equipment", "travel",
    "password", "acceptable-use", "laptop", "device", "security",
    "onboarding", "access-request", "_index"
)

def _list_md_files(repo_path: str) -> list[str]:
    encoded_path = urllib.parse.quote(repo_path, safe="")
    url = f"{GITLAB_API_TREE}?path={encoded_path}&per_page=100"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            entries = json.loads(resp.read().decode("utf-8"))
        return [
            item["path"]
            for item in entries
            if item.get("type") == "blob" and item.get("name", "").endswith(".md")
        ]
    except Exception:
        return []

def download_handbook(force: bool = False) -> tuple[list[str], list[str]]:
    base_dir = os.path.join("data", "handbook")
    ok_files, failed_files = [], []

    for dept, dirs in DEPARTMENT_DIRS.items():
        dept_dir = os.path.join(base_dir, dept)
        os.makedirs(dept_dir, exist_ok=True)

        candidate_paths: list[str] = []
        for d in dirs:
            candidate_paths.extend(_list_md_files(d))

        # Filter to policy-relevant markdown files and cap at 4 per department
        selected = [
            p for p in candidate_paths
            if any(k in os.path.basename(p).lower() for k in TARGET_KEYWORDS)
        ][:4]

        for repo_path in selected:
            parent_slug = os.path.basename(os.path.dirname(repo_path))
            base_name = os.path.basename(repo_path)
            filename = f"{parent_slug}.md" if base_name == "_index.md" else base_name
            dest = os.path.join(dept_dir, filename)

            if not force and os.path.exists(dest) and os.path.getsize(dest) > 300:
                ok_files.append(f"{dept}/{filename}")
                continue

            raw_url = GITLAB_RAW_BASE + urllib.parse.quote(repo_path)
            try:
                req = urllib.request.Request(raw_url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    content = resp.read()
                if b"<!DOCTYPE html>" in content[:300] or len(content) < 300:
                    raise ValueError("Invalid HTML or empty response")
                with open(dest, "wb") as out:
                    out.write(content)
                ok_files.append(f"{dept}/{filename}")
            except Exception as e:
                failed_files.append(f"{dept}/{filename} ({e})")

    return ok_files, failed_files

if __name__ == "__main__":
    ok, failed = download_handbook(force=True)
    print(f"Downloaded {len(ok)} files:", ok)
    if failed:
        print("Failed:", failed)
