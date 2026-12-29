# JobPilot

A local, command-line job-search and application engine in Python. It searches LinkedIn, Naukri, Wellfound, Indeed and Internshala in a browser you are signed into, scores postings against your resume with Gemini, and fills application forms. Runs are dry runs unless you pass `--live`, and nothing is sent without your yes for that job, that day. `profiles` and `naukri-refresh` edit your site profiles without `--live` (see below).

The defaults target entry-level AI and Generative AI roles in India; edit `config.yaml` for anything else.

`search.roles` decides what counts as a relevant job and how text about you is worded:

- **AI roles only** (the default; machine learning, ML, deep learning, computer vision and data scientist roles count as AI roles): a posting must be substantively AI/GenAI/LLM work, or its title must match one of your roles that has no AI word in it, and cover notes, headlines and profile copy are worded for AI roles.
- **Other roles** (for example `Backend Developer` or `Data Analyst`): a posting's title must contain every word of one of your roles ("engineer" and "developer" count as the same word). Cover notes, emails, profile copy, the tailored CV's skill headings and the search feeds carry no AI wording of their own; skills from your resume are still listed.
- **A mix**: AI postings and title matches are both kept; AI wording is used only for the AI postings, and profile copy names your configured roles.

A word that is part of one of your non-AI roles is ignored in `search.exclude_title_terms` and `matching.senior_title_keywords`, so asking for `Data Analyst` or `Product Manager` is not cancelled by the shipped lists.

## Responsible use

**Read this before running anything.**

> **Warning:** LinkedIn and other job sites forbid automated applying, and automated browsing can breach their terms. Your account may be restricted or permanently banned. You are responsible for how you use this tool.

- This covers LinkedIn, Naukri, Indeed, Wellfound, Internshala and other sites. **You use this at your own risk.** Delays, daily caps and your approval do not make it permitted or undetectable.
- You are responsible for everything submitted in your name; AI-written answers can be wrong. Read them before you say yes.
- CAPTCHAs, robot checks, sign-ins and one-time codes are left to you. The tool stops and does not try to get past them.
- Do not use it to misstate your experience or to send unwanted email.
- Your resume text, profile, job posts and form questions are sent to Google's Gemini API.

## Your approval comes first

No application is sent without your yes. A yes covers one job, one calendar day and the exact CV, letter, answers and profile you were shown. If any of them changes, or the day ends, the job is not sent.

```powershell
python main.py run                  # dry run: search, score, fill, send nothing
python main.py today                # today's list; python -m jobpilot.approvals show <id> prints one job in full
python main.py approve-today 12 15  # or --all-shown: every job on the list as last shown, without warnings
python main.py run --live           # sends only what you approved today
```

The dashboard (`python main.py dashboard`, on this computer only) shows the same list and records the same approval.

- A live run fills a form you have not approved, without sending it, so that its answers appear on your list (`workflow.review_lane: true`). `python main.py review` shows what is waiting.
- A job is recorded as `applied` only when the site confirms it. After a click on Submit without a confirmation it is marked not verified and is never sent a second time.
- A site gets at most 10 applications a day; `daily_cap` can lower that, never raise it.
- A site with `enabled: false` in `config.yaml` is never searched, read, filled or sent to, including by the profile commands. The shipped config switches Indeed off.
- A run emails no recruiter. Follow-up emails are saved as drafts and never sent for you, and the shipped `email.daily_cap: 0` keeps recruiter email off.

## Commands that edit your profiles

**These change real accounts, without your daily yes and without `--live`:**

- `python main.py profiles` edits your site profiles after asking per field (`--yes` skips the questions). Use `--audit-only` or `--generate-only` to avoid edits.
- `python main.py naukri-refresh` tweaks your Naukri headline and re-uploads your resume when it is the one uploaded before. A changed `data/resume.pdf` replaces the CV there only with `platforms.naukri.replace_cv_when_changed: true`.

`autopilot --live` (and `daemon --live`, which runs it) does the Naukri refresh and the profile update only with `profile_sync_approved: true` in `config.yaml` (shipped `false`); it then does them about weekly without asking. `run --live` does neither.

What `profiles` writes about your wishes comes only from your own settings, and only where the site has nothing yet:

- Wellfound primary and open-to roles: `search.roles`.
- Wellfound US visa sponsorship and authorisation: `logistics.require_us_visa_sponsorship` and `logistics.work_authorization_us`.
- Wellfound expected salary: `compensation.expected_ctc_inr`.
- Wellfound career goal and markets: `wellfound.career_goal` and `wellfound.markets`.
- Naukri IT skills: only skills listed with their years in `experience.skill_years`.

Roles, markets and IT skills are picked only when the site offers exactly the name you wrote (any case); otherwise they are left for you. Experience, education and project entries come from `data/profile.json` and can overwrite what is on the site, so check those fields before confirming them.

Anything unset is left for you, including Wellfound's job-interest and other culture questions, which are never ticked. The unattended weekly sync does not touch Wellfound roles, preferences or culture.

On external and unfamiliar sites, a cookie banner is closed only with its reject or necessary-only button (never "Accept"), also in a dry run. If an Apply button only opens a sign-in window, the job is left as manual for you to sign in once. An "Apply on company website" button is followed as a hand-off, not treated as the final submit.

## How it works

```
main.py (CLI)
  -> jobpilot/engine.py        discover -> match -> tailor -> apply
       platforms/              one adapter per site, plus external forms
       matcher.py              seniority, spam, duplicate and score filters
       tailor.py, ats_resume.py  cover notes and a one-page LaTeX resume
       forms.py                answers from data/answers.yaml, profile, Gemini
       approvals.py            your daily yes, checked again right before Submit
       document_checks.py      cleans posts before the AI reads them, flags unsupported claims
       ai_browser_agent.py     fallback for unfamiliar forms
       tracker.py              SQLite state in data/
  -> dashboard.py              local Flask page
```

## Setup

Developed and tested on Windows with Google Chrome. Other systems are untested, and `schedule-task` is Windows only. You need Python (tested with 3.14) and a Gemini API key. A LaTeX install with `lualatex` (e.g. MiKTeX) is needed for tailored PDF resumes.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
playwright install chromium
Copy-Item .env.example .env
New-Item -ItemType Directory -Force data
Copy-Item examples\answers.example.yaml data\answers.yaml
```

1. Set `GEMINI_API_KEY` in `.env`.
2. Put your resume at `data/resume.pdf`.
3. Replace the `FILL_ME` values in `data/answers.yaml`, and **every** fictional value in `config.yaml`, with your own. What you leave as `FILL_ME` is never guessed.
4. Parse the resume: `python main.py setup`. This writes `data/profile.json` ([example](examples/profile.example.json)); check it for errors.
5. Open the browser with `python main.py chrome`, then sign in to each site by hand (`python main.py login indeed` or `login internshala` opens those two). The tool does not ask for or store your passwords.
6. Check everything: `python main.py doctor`.

Optional Gmail: put an OAuth client file at `data/gmail_credentials.json` and run `python main.py gmail-auth`, or set the SMTP variables in `.env`.

Optional `browser.driver: browse` uses the opencode browser extension in your own Chrome; its `browse` executable is installed separately.

## Dry run first

```powershell
python main.py autopilot
python main.py status
python main.py dashboard
```

A dry run still opens job sites, fills forms and calls Gemini, but stops before the final submit. Read `data/daily_summary.md`, then approve as shown above.

Every `--live` command, `naukri-refresh`, and `profiles` (except with `--audit-only` or `--generate-only`) refuse to start if `data/answers.yaml` is missing, if no name, email or phone is set, or if those or the links, employer, school, project or certificate in `data/answers.yaml` or `data/profile.json` are still the shipped example's (or `FILL_ME` for name, email and phone). `doctor` reports the same. `run --live` and `autopilot --live` also refuse until a dry run has completed.

## Other commands

| Command | Purpose |
|---|---|
| `python main.py apply-url <url> [--resume file.pdf] [--live]` | One job; sent only if you approved it today |
| `python main.py add-job <url>` | Save a job by its link; opens no browser |
| `python main.py apply-manual [--live]` | AI browser agent fills the forms of manual jobs; never submits |
| `python main.py retry-manual` | Re-queue jobs whose questions can now be answered |
| `python main.py train` | Answer pending questions |
| `python main.py kits` / `mark-applied <id>` | Jobs to apply to by hand |
| `python main.py outcome <id> reply` / `outcomes` | Record and view results |
| `python main.py login <site>` | Open a site for sign-in |
| `python main.py daemon [--live]` | Repeat autopilot every few hours |
| `python main.py schedule-task --time 10:00` (`--remove`, `--print-only`) | Windows daily task; `--print-only` only shows the command and changes nothing |

Add `--help` to any command for its options.

## Tests

```powershell
python -m pytest
```

## Credits

Built with AI coding tools.

`tools/vendor/` holds two MIT tools, listed with their sources in [tools/vendor/README.md](tools/vendor/README.md): the claim checker behind `tools/check_facts.py`, and a job-post cleaner that needs Node (a simpler check is used without it).

The tailored resume layout in `jobpilot/ats_resume.py` is based on the jake-onepage template, [Jake's Resume](https://github.com/jakegut/resume) by Jake Gutierrez, itself based on [sb2nov/resume](https://github.com/sb2nov/resume). Both are MIT licensed:

- Copyright (c) 2020 Jake Gutierrez
- Copyright (c) 2026 Sourabh Bajaj

The MIT permission notice in [LICENSE](LICENSE) applies to those portions under the copyright lines above.

## License

[MIT](LICENSE)
