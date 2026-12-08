import os
import json
import urllib.request
import urllib.parse

GITLAB_API_TREE = "https://gitlab.com/api/v4/projects/gitlab-com%2Fcontent-sites%2Fhandbook/repository/tree"
GITLAB_RAW_BASE = "https://gitlab.com/gitlab-com/content-sites/handbook/-/raw/main/"

VERIFIED_DIRECT_FILES = {
    "HR & Leave": {
        "paid_time_off.md": "content/handbook/people-group/paid-time-off.md",
        "general_and_entity_benefits.md": "content/handbook/total-rewards/benefits/general-and-entity-benefits/_index.md",
        "parental_leave.md": "content/handbook/total-rewards/benefits/general-and-entity-benefits/parental-leave.md",
        "relocation.md": "content/handbook/total-rewards/benefits/general-and-entity-benefits/relocation.md",
    },
    "Expenses": {
        "global_travel_and_expenses.md": "content/handbook/finance/expenses.md",
        "office_equipment_supplies.md": "content/handbook/finance/procurement/office-equipment-supplies.md",
    },
    "IT & Security": {
        "it_handbook_and_laptops.md": "content/handbook/it/_index.md",
        "password_standard.md": "content/handbook/security/password-standard.md",
        "acceptable_use_policy.md": "content/handbook/legal/acceptable-use-policy.md",
    },
    "Onboarding": {
        "general_onboarding.md": "content/handbook/people-group/general-onboarding/_index.md",
        "access_requests.md": "content/handbook/business-technology/team-member-enablement/onboarding-access-requests/access-requests/_index.md",
    },
}

EXTRA_TREE_DIRS = {
    "HR & Leave": "content/handbook/people-group/paid-time-off",
    "Expenses": "content/handbook/finance",
    "IT & Security": "content/handbook/it",
    "Onboarding": "content/handbook/people-group/general-onboarding",
}

def _fetch_raw(repo_path: str) -> bytes | None:
    raw_url = GITLAB_RAW_BASE + urllib.parse.quote(repo_path)
    req = urllib.request.Request(raw_url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            content = resp.read()
        if b"<!DOCTYPE html>" in content[:300] or len(content) < 300:
            return None
        return content
    except Exception:
        return None

def _list_tree_blobs(repo_path: str) -> list[str]:
    encoded_path = urllib.parse.quote(repo_path, safe="")
    url = f"{GITLAB_API_TREE}?path={encoded_path}&recursive=true&per_page=50"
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

    # Step 1: Download verified direct files
    for dept, files in VERIFIED_DIRECT_FILES.items():
        dept_dir = os.path.join(base_dir, dept)
        os.makedirs(dept_dir, exist_ok=True)
        for filename, repo_path in files.items():
            dest = os.path.join(dept_dir, filename)
            if not force and os.path.exists(dest) and os.path.getsize(dest) > 300:
                ok_files.append(f"{dept}/{filename}")
                continue
            content = _fetch_raw(repo_path)
            if content:
                with open(dest, "wb") as out:
                    out.write(content)
                ok_files.append(f"{dept}/{filename}")
            else:
                failed_files.append(f"{dept}/{filename}")

    # Step 2: Top up each department to 4 docs via Tree API using unique filenames
    for dept, tree_dir in EXTRA_TREE_DIRS.items():
        dept_dir = os.path.join(base_dir, dept)
        existing_count = len([f for f in os.listdir(dept_dir) if f.endswith(".md")])
        if existing_count >= 4:
            continue

        for repo_path in _list_tree_blobs(tree_dir):
            if existing_count >= 4:
                break
            parent_slug = os.path.basename(os.path.dirname(repo_path))
            base_slug = os.path.basename(repo_path)
            unique_name = f"{parent_slug}__{base_slug}"
            dest = os.path.join(dept_dir, unique_name)
            if os.path.exists(dest):
                continue
            content = _fetch_raw(repo_path)
            if content:
                with open(dest, "wb") as out:
                    out.write(content)
                ok_files.append(f"{dept}/{unique_name}")
                existing_count += 1

    return ok_files, failed_files

if __name__ == "__main__":
    ok, failed = download_handbook(force=True)
    print(f"Downloaded {len(ok)} files:", ok)
