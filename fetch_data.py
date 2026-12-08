import os
import urllib.request

HANDBOOK_FILES = {
    "HR & Leave": {
        "paid_time_off.md": "https://gitlab.com/gitlab-com/content-sites/handbook/-/raw/main/content/handbook/people-group/paid-time-off.md",
        "taking_time_off.md": "https://gitlab.com/gitlab-com/content-sites/handbook/-/raw/main/content/handbook/people-group/paid-time-off/taking-time-off.md",
        "public_holidays.md": "https://gitlab.com/gitlab-com/content-sites/handbook/-/raw/main/content/handbook/people-group/paid-time-off/public-holidays.md",
        "parental_leave.md": "https://gitlab.com/gitlab-com/content-sites/handbook/-/raw/main/content/handbook/total-rewards/benefits/general-and-entity-benefits/parental-leave.md",
        "relocation.md": "https://gitlab.com/gitlab-com/content-sites/handbook/-/raw/main/content/handbook/total-rewards/benefits/general-and-entity-benefits/relocation.md",
    },
    "Expenses": {
        "global_travel_and_expenses.md": "https://gitlab.com/gitlab-com/content-sites/handbook/-/raw/main/content/handbook/finance/expenses.md",
        "home_office_equipment.md": "https://gitlab.com/gitlab-com/content-sites/handbook/-/raw/main/content/handbook/finance/procurement/office-equipment-supplies.md",
    },
    "IT & Security": {
        "password_standard.md": "https://gitlab.com/gitlab-com/content-sites/handbook/-/raw/main/content/handbook/security/password-standard.md",
        "laptop_management.md": "https://gitlab.com/gitlab-com/content-sites/handbook/-/raw/main/content/handbook/eta/corporate-it/end-user-services/laptop-management/_index.md",
        "acceptable_use.md": "https://gitlab.com/gitlab-com/content-sites/handbook/-/raw/main/content/handbook/legal/acceptable-use-policy.md",
    },
    "Onboarding": {
        "general_onboarding.md": "https://gitlab.com/gitlab-com/content-sites/handbook/-/raw/main/content/handbook/people-group/general-onboarding/_index.md",
        "access_requests.md": "https://gitlab.com/gitlab-com/content-sites/handbook/-/raw/main/content/handbook/business-technology/team-member-enablement/onboarding-access-requests/access-requests/_index.md",
    },
}

def download_handbook() -> int:
    base_dir = os.path.join("data", "handbook")
    downloaded = 0
    for dept, files in HANDBOOK_FILES.items():
        dept_dir = os.path.join(base_dir, dept)
        os.makedirs(dept_dir, exist_ok=True)
        for filename, url in files.items():
            dest = os.path.join(dept_dir, filename)
            if os.path.exists(dest) and os.path.getsize(dest) > 0:
                downloaded += 1
                continue
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=15) as resp, open(dest, "wb") as out:
                    out.write(resp.read())
                downloaded += 1
                print(f"[OK] {dept}/{filename}")
            except Exception as e:
                print(f"[SKIP] {filename}: {e}")
    return downloaded

if __name__ == "__main__":
    download_handbook()
