# JobPilot

A local, command-line job-search and application engine in Python. It searches LinkedIn, Naukri, Wellfound, Indeed and Internshala in a browser you are signed into, scores postings against your resume with Gemini, and fills application forms. Runs are dry runs unless you pass `--live` (two commands are exceptions, see below).

The defaults target entry-level AI and Generative AI roles in India; edit `config.yaml` for anything else.

`search.roles` decides what counts as a relevant job and how text about you is worded:

- **AI roles only** (the default; machine learning, ML, deep learning, computer vision and data scientist roles count as AI roles): a posting must be substantively AI/GenAI/LLM work, or its title must match one of your roles that has no AI word in it, and cover notes, headlines and profile copy are worded for AI roles.
- **Other roles** (for example `Backend Developer` or `Data Analyst`): a posting's title must contain every word of one of your roles ("engineer" and "developer" count as the same word). Cover notes, emails, profile copy, the tailored CV's skill headings and the search feeds carry no AI wording of their own; skills from your resume are still listed.
- **A mix**: AI postings and title matches are both kept; AI wording is used only for the AI postings, and profile copy names your configured roles.

A word that is part of one of your non-AI roles is ignored in `search.exclude_title_terms` and `matching.senior_title_keywords`, so asking for `Data Analyst` or `Product Manager` is not cancelled by the shipped lists.

## Responsible use

**Read this before running anything.**

> **Warning:** LinkedIn and other job sites forbid automated applying. Your account may be restricted or permanently banned. You are responsible for how you use this tool.

- This covers LinkedIn, Naukri, Indeed, Wellfound, Internshala and other sites. **You use this at your own risk.** Delays and daily caps do not make it permitted or undetectable.
- Use dry runs and manual review. You are responsible for everything submitted in your name; AI-written answers can be wrong.
- Do not use it to misstate your experience or to send unwanted email.
- Your resume text, profile and form questions are sent to Google's Gemini API.

**These change real accounts, including without `--live`:**

- `python main.py profiles` edits your site profiles after asking per field (`--yes` skips the questions). Use `--audit-only` or `--generate-only` to avoid edits.
- `python main.py naukri-refresh` re-uploads your resume to Naukri and tweaks the headline.

Also, `autopilot --live` (and `daemon --live`, which runs it) refreshes Naukri and updates site profiles **without asking**, about weekly. This happens before the first-dry-run check. `run --live` does neither.

What `profiles` writes about your wishes comes only from your own settings, and only where the site has nothing yet:

- Wellfound primary and open-to roles: `search.roles`.
- Wellfound US visa sponsorship and authorisation: `logistics.require_us_visa_sponsorship` and `logistics.work_authorization_us`.
- Wellfound career goal and markets: `wellfound.career_goal` and `wellfound.markets`.
- Naukri IT skills: only skills listed with their years in `experience.skill_years`.

Roles, markets and IT skills are picked only when the site offers exactly the name you wrote (any case); otherwise they are left for you. The experience section is not covered by these rules: `profiles` can overwrite the title and description of an existing experience entry, so check that field before confirming it.

Anything unset is left for you, including Wellfound's job-interest and other culture questions, which are never ticked. The unattended weekly sync does not touch Wellfound roles, preferences or culture.

A live run can also email a recruiter, with your resume, when an address is printed in the posting.

On external and unfamiliar sites, a cookie banner is closed only with its reject or necessary-only button (never "Accept"), also in a dry run. If an Apply button only opens a sign-in window, the job is left as manual for you to sign in once. An "Apply on company website" button is followed as a hand-off, not treated as the final submit.

## How it works

```
main.py (CLI)
  -> jobpilot/engine.py        discover -> match -> tailor -> apply
       platforms/              one adapter per site, plus external forms
       matcher.py              seniority, spam, duplicate and score filters
       tailor.py, ats_resume.py  cover notes and a one-page LaTeX resume
       forms.py                answers from data/answers.yaml, profile, Gemini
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

A dry run still opens job sites, fills forms and calls Gemini, but stops before the final submit. Read `data/daily_summary.md`. Only then:

```powershell
python main.py run --live
```

Every `--live` command, `naukri-refresh`, and `profiles` (except with `--audit-only` or `--generate-only`) refuse to start if `data/answers.yaml` is missing, if no name, email or phone is set, or if those or the links, employer, school, project or certificate in `data/answers.yaml` or `data/profile.json` are still the shipped example's (or `FILL_ME` for name, email and phone). `doctor` reports the same.

`run` and `autopilot` also refuse `--live` until a dry run has completed. `apply-url` and `apply-manual` do not have that gate.

## Review lane

With `workflow.review_lane: true` (the default), a live run does not submit a form that needs an AI-written answer. It parks it for you. Jobs asking for more experience than `matching.max_years_experience` are always parked.

```powershell
python main.py review
python main.py approve 12 15
python main.py run --live
```

`approve --all` approves everything waiting; read the answers first. `apply-manual --no-review` turns the lane off for that run.

## Other commands

| Command | Purpose |
|---|---|
| `python main.py apply-url <url> [--resume file.pdf] [--live]` | One job |
| `python main.py apply-manual [--live]` | AI browser agent works through manual jobs |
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

The tailored resume layout in `jobpilot/ats_resume.py` is based on the jake-onepage template, [Jake's Resume](https://github.com/jakegut/resume) by Jake Gutierrez, itself based on [sb2nov/resume](https://github.com/sb2nov/resume). Both are MIT licensed:

- Copyright (c) 2020 Jake Gutierrez
- Copyright (c) 2026 Sourabh Bajaj

The MIT permission notice in [LICENSE](LICENSE) applies to those portions under the copyright lines above.

## License

[MIT](LICENSE)
