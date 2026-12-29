"""Reads a form question as a whole, to know which saved fact it asks for.

A saved fact may only be given when every word of the question is understood. The question is put
into plain lower-case words, request words ("Please enter your ...") are taken off, and what is left
must match one topic from start to end. One word nobody listed ("unable", "father's", "only", "in
night shifts", "class 12") means: not understood, and the question goes to the user.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, NamedTuple

from jobpilot.matcher import (
    _ABROAD_PLACES,
    _ABROAD_RE,
    _INDIA_PLACES,
    _US_CODE_RE,
    job_region,
    strip_site_footer,
)


class Reading(NamedTuple):
    """The saved fact a question asks for, and what the question says about it."""

    section: str
    key: str
    places: tuple[str, ...] = ()
    years: tuple[int, ...] = ()  # the years or the number of years named
    skill: str = ""
    kind: str = ""  # experience: "full_time", "freelance", "both" or ""
    yes_no: bool = False
    country: str = ""  # the country a permission question names


# These saved facts are true of India. When the question names no place, it means the country of the job.
_ONLY_IN_INDIA = frozenset({"require_visa_sponsorship", "work_authorization_india", "works_without_sponsorship",
                            "willing_to_relocate", "comfortable_onsite", "comfortable_hybrid"})
PERMISSION_KEYS = frozenset({"require_visa_sponsorship", "work_authorization_india", "works_without_sponsorship"})
_US_KEYS = {"require_visa_sponsorship": "us_visa_sponsorship_needed", "work_authorization_india": "us_work_authorization",
            "works_without_sponsorship": "us_work_without_sponsorship"}


def means_the_jobs_country(reading: Reading | None) -> bool:
    return reading is not None and reading.key in _ONLY_IN_INDIA and not reading.country and not reading.places


def about_the_us(reading: Reading) -> Reading:
    """The same permission question, asked by a job in the United States."""
    return reading._replace(key=_US_KEYS.get(reading.key, reading.key), country="usa")


_US_PLACE_RE = re.compile(
    r"\b(?:united\s+states|u\.?s\.?a|u\.s\.?|(?<!latin )(?<!south )(?<!north )america|new\s+york|san\s+(?:francisco|diego|jose)|bay\s+area|"
    r"silicon\s+valley|los\s+angeles|palo\s+alto|mountain\s+view|seattle|boston|chicago|austin|dallas|houston|denver|atlanta|miami|"
    r"philadelphia|washington|california|texas|florida|massachusetts|virginia|new\s+jersey|colorado|illinois|north\s+carolina)(?![a-z])",
    re.I,
)


def job_country(job: dict[str, Any] | None) -> str:
    """"india", "usa", "abroad", "unclear" when an unplaced posting names a foreign country, or "" when nothing says so."""
    place, text = str((job or {}).get("location") or ""), str((job or {}).get("description") or "")
    region = job_region(place, text)
    if region == "abroad":
        named = _US_PLACE_RE.search(place) or _US_CODE_RE.search(place)
        return "usa" if named and not _ABROAD_RE.search(_US_PLACE_RE.sub(" ", place)) else "abroad"
    if region:
        return region
    whole = f"{place}\n{strip_site_footer(text)}"
    return "unclear" if _ABROAD_RE.search(whole) or _US_CODE_RE.search(whole) else ""


def words(text: str) -> frozenset[str]:
    return frozenset(text.split())


# ---- plain words

_SAME_WORDS = [
    (re.compile(pattern), " " + word + " ")
    for pattern, word in (
        (r"\be[\s-]?mail\b", "email"), (r"\bon[\s-]site\b", "onsite"), (r"\bin[\s-]office\b", "in office"),
        (r"\bfull[\s-]?time\b", "fulltime"), (r"\bpart[\s-]?time\b", "parttime"), (r"\bweb[\s-]site\b", "website"),
        (r"\bunited\s+states(?:\s+of\s+america)?\b", "usa"), (r"\bh-?1-?b\b", "h1b"),
        (r"\blinked in\b", "linkedin"), (r"\bgit hub\b", "github"), (r"\bwhats app\b", "whatsapp"),
        (r"\b(?:years?|yrs?)\b(?:\s*\(s\))?", "years"), (r"\b(?:months?|mos)\b(?:\s*\(s\))?", "months"),
        (r"\b10\s*\+\s*2\b", "12th"), (r"\+", "plus"), (r"%", "percent"), (r"#", "sharp"), (r"&", "and"),
        (r"\$", "usd"), (r"\u20b9", "inr"), (r"[<>=]", "compared"), (r"\bdon['\u2019]?t\b", "do not"),
        (r"\bpass(?:ed|ing)?[\s-]*outs?\b", "passout"), (r"\be[\s.-]?ctc\b", "expected ctc"), (r"\bc[\s.-]?ctc\b", "current ctc"),
        (r"\bat[\s-]?least\b", "at least"), (r"\bpresently\b", "currently"),
    )
]


def plain_words(text: str) -> str:
    """'currentEmployer (Optional)*' is 'current employer optional'. A letter of another script stays a strange word."""
    raw = (text or "").strip()
    if not re.search(r"\s", raw):  # a field name, not a sentence that names LangChain
        raw = re.sub(r"([a-z])([A-Z])", r"\1 \2", raw)
    raw = re.sub(r"(?<![A-Za-z.])U\.?S\.?(?:A\.?)?(?![A-Za-z])", " usa ", raw)
    raw = "".join(c for c in unicodedata.normalize("NFKD", raw.replace("\u20b9", " INR ")) if not unicodedata.combining(c))
    low = re.sub(r"(\d)\s*[-\u2013\u2014]\s*(?=\d)", r"\1 to ", raw.lower()).replace("_", " ").replace("authoris", "authoriz")
    low = re.sub(r"\b([a-z])\.(?=[a-z]\b)", r"\1", low)  # "s.s.c" and "b.s." are one word each
    for pattern, word in _SAME_WORDS:
        low = pattern.sub(word, low)
    low = "".join(c if c.isascii() else (" foreign " if c.isalpha() else " ") for c in low)
    return " ".join(re.sub(r"[^a-z0-9]+", " ", low).split())


_FILLER_BRACKET_RE = re.compile(
    r"[(\[]\s*(?:optional|required|mandatory|if\s+any|if\s+applicable|if\s+available|yes\s*(?:/|or)?\s*no|y\s*/\s*n)\s*[)\]]", re.I
)
_LEAD_RE = re.compile(
    r"^(?:(?:can|could|may|would|will) (?:you|we|i) (?:have |get |know )?)?(?:enter|type|select|choose|pick|provide|specify|mention|"
    r"indicate|share|give|write|add|input|confirm|submit|paste|send|tell|let us know|fill in)(?: us| me| with us)? |"
    r"^(?:may|can|could) (?:we|i) (?:have|get|know) |^(?:what|which|who) (?:is|s|are) |^whats |"
    r"^state (?=your |the |whether )|^in (?=which |what )"
)
_TAIL_RE = re.compile(r" (?:here|below|yes no|if any|if applicable|with us)$")


def question_core(question: str) -> str:
    """The question without request words, articles and 'your'."""
    text = re.sub(r"\*\s*\w+\s*\(optional\)\s*$", "*", question or "")  # "Work email * Phone (optional)": the next field
    text = _FILLER_BRACKET_RE.sub(" ", text)
    key = plain_words(re.sub(r"\*\s*(?:\(?required\)?)?\s*$", " ", text, flags=re.I))
    key = re.sub(r"\b(?:please|kindly) (?:state )?|\b(?:kindly|please)$", "", key)
    for _ in range(2):
        key = _TAIL_RE.sub("", _LEAD_RE.sub("", key, count=1), count=1)
    key = re.sub(r"\byour (?:own )?name\b", "full name", key)
    return " ".join(re.sub(r"\b(?:your|the|a|an)\b", " ", key).split())


# ---- the parts topics are made of

_CITY = rf"(?:greater noida|{_INDIA_PLACES}|punjab|kota|meerut|gwalior|jabalpur|himachal pradesh)"
_PLACES = rf"(?:{_CITY})(?: (?:or |and )?{_CITY})*"
_AREA = r"(?: (?:city|region|area))?"
_READY = (
    r"(?:(?:(?:are|will|would) you (?:be )?)?(?:willing|open|ready|able|comfortable|ok|okay|fine|happy|prepared|flexible)"
    r"(?: (?:to|with|for|about))?|(?:can|could|would|will) you)"
)
_THIS_JOB = r"(?: (?:for|in) this (?:role|job|position|opportunity))?"
_JOB_NOUN = r"(?: (?:work|working|job|role|position|mode|model|set ?up|setting|environment|arrangement|schedule))*"
_WORK = r"(?:work(?:ing)? )?(?:in |from )?"
_LIVE = r"(?:live|reside|living|residing|based|located|staying)"
_PHONE = r"(?:phone|mobile|cell|telephone|whatsapp)"
_PHONE_NO = rf"(?:(?:primary|personal|current|contact) )*(?:{_PHONE} )*(?:{_PHONE}|contact number|contact no)(?: number| no)?(?: {_PHONE})?"
_LINK = r"(?: (?:profile|page|account|url|link|id|username|handle|address))*"
_LINK_TO = r"(?:(?:profile )?(?:url|link)s? (?:to|of|for) )?"
_YEAR = r"(?:19|20)\d\d"
_YEARS_LIST = rf"(?P<years>{_YEAR}(?:(?: or| and| to)? {_YEAR})*)"
_GRADUATION = r"(?:graduation|degree|college|bachelor s degree|bachelors degree|undergraduate degree)"
_SPONSOR = r"(?:visa sponsorship|sponsorship|visa)"
_IN_COUNTRY = (
    r"(?: (?:to work )?in (?:this country|country (?:where|in which) (?:this )?(?:job|role|position) is (?:located|based))|"
    r" (?:in|for|to work in|to work|for employment(?: in)?|for employment visa status(?: in)?) ?(?P<country>india|usa)?)?"
)
_WHEN = r"(?: (?:now|now or in future|in future|currently|now or later))?"
_NOW = r"(?:now |now or in future |in future |currently |ever )?"
_ALLOWED = r"(?:legally |currently )*(?:authorized|eligible|permitted|allowed|entitled)(?: legally)?"

_COUNTED = r"(?P<count>\d+|one|two|three|four|five)"
_JOIN = r"(?:join|start)(?: us| working| work)?"
_BOND = r"(?:(?:service |employment )?(?:agreement|bond)|commitment)"

_TOPICS: list[tuple[str, tuple[str, str]]] = [
    # who you are and how to reach you
    (r"(?:legal )?first name|given name|first name given name", ("personal", "first_name")),
    (r"(?:legal )?last name|surname|family name|last name surname|surname last name", ("personal", "last_name")),
    (r"(?:(?:candidate|applicant)(?: s)? )?(?:legal |complete )?full (?:legal )?name|(?:full )?name of (?:candidate|applicant)|"
     r"(?:candidate|applicant)(?: s)? name|first (?:name )?(?:and )?last name|name first (?:and )?last", ("personal", "full_name")),
    (r"salutation|name prefix|title prefix", ("personal", "salutation")),
    (r"(?:(?:work|personal|primary|current|contact) )?email(?: address| id)?", ("personal", "email")),
    (rf"(?:local|10 digit) {_PHONE_NO}|{_PHONE_NO} (?:without|excluding) country(?: code)?|{_PHONE_NO} 10 digits?", ("personal", "phone_local")),
    (rf"(?:{_PHONE_NO} )?country (?:dial |phone )?code|dial code", ("personal", "country_code")),
    (rf"{_PHONE_NO}(?: (?:with|including) country code| are you on whatsapp)?", ("personal", "phone")),
    (rf"{_LINK_TO}linkedin{_LINK}(?: (?:or )?portfolio{_LINK})?", ("personal", "linkedin_url")),
    (rf"{_LINK_TO}github(?: or)?(?: portfolio)?{_LINK}", ("personal", "github_url")),
    (rf"{_LINK_TO}(?:personal )?(?:portfolio(?: or)?(?: website| site)?|website|website portfolio|personal site){_LINK}", ("personal", "portfolio_url")),
    # where you live, and where you would like to work
    (rf"(?:country(?: of (?:current )?residence| name| region)?|(?:current|present|home|residence) country|"
     rf"(?:which |what )?country (?:do|are) you (?:currently )?{_LIVE}(?: in)?|country you (?:currently )?{_LIVE} in)", ("personal", "country")),
    (rf"(?:state(?: or)?(?: province| name)?|province|(?:home|current|present|residential) state|state of (?:current )?residen(?:ce|cy)|"
     rf"(?:which |what )?state (?:do|are) you (?:currently )?{_LIVE}(?: in)?)", ("personal", "state")),
    (rf"(?:(?:current|present|residential) )?(?:city|city town|town city|city and state|location|location city|city state|city of residence|location of residence)|"
     rf"city of current residence|where (?:are|do) you (?:currently |presently )?{_LIVE}(?: currently)?|"
     rf"(?:which |what )?city (?:do|are) you (?:currently )?{_LIVE}(?: in)?|current city are you willing to relocate", ("personal", "city")),
    (r"preferred (?:work |job )?(?:locations?|city|cities)(?: for work)?|(?:work |job )?location preferences?|"
     r"(?:which |what )?(?:city|cities|locations?) (?:are|would) you (?:be )?(?:willing to (?:relocate|move) to|willing to work in|like to work in|"
     r"prefer to work in|prefer)", ("logistics", "preferred_locations")),
    # when you can start
    (r"are you (?:currently )?(?:serving|on) (?:any )?notice period(?: currently)?", ("availability", "serving_notice_period")),
    (r"notice period (?:in |number of )?days|how many days (?:of )?(?:is )?notice(?: period)?(?: do you have)?", ("availability", "notice_period_days")),
    (r"notice period (?:in |number of )?months", ("availability", "notice_period_months")),
    (rf"(?:(?:can|could|will|would) you|(?:are you|will you be|would you be) (?:able|available|ready|willing) to) {_JOIN} (?:within|in) "
     rf"(?:{_COUNTED} )?(?P<unit>days?|weeks?|months)(?: if selected)?", ("availability", "available_within")),
    (r"(?:ws |current |official )?notice(?: period)?(?: at (?:current|present) (?:company|job|employer))?|how long is notice period|"
     r"how (?:soon|early|quickly) (?:can you|are you available to) (?:join|start)(?: us)?", ("availability", "notice_period")),
    (r"(?:when (?:is|are) )?(?:earliest|expected|available|availability|possible)(?: (?:possible|available))? (?:(?:start|starting|joining|join) date|date (?:of|for) joining)|"
     r"(?:when (?:is|are) )?earliest (?:possible )?(?:availability|avaiablity|start|joining)(?: to (?:start|join))?(?: in fulltime role)?|"
     rf"(?:when|date) (?:can you|you can|could you) {_JOIN}|"
     rf"when (?:are you|will you be|would you be) (?:available|able|ready) to {_JOIN}", ("availability", "earliest_start_date")),
    (r"(?:are you )?(?:immediately available|available immediately)(?: to (?:join|start|work))?|can you (?:join|start) immediately|"
     r"(?:are you )?(?:able |available |ready )to (?:join|start) immediately|(?:are you )?immediate joiner", ("availability", "available_immediately")),
    # how you may work
    (rf"{_READY} (?:relocate|relocating|relocation)(?: (?:to|within|in|across|anywhere in) (?:(?P<places>{_PLACES}){_AREA}|another city|another state))?"
     rf"{_THIS_JOB}(?: if (?:required|needed|selected))?", ("logistics", "willing_to_relocate")),
    (rf"{_READY} {_WORK}(?:fully )?(?:remotely|remote|home){_JOB_NOUN}{_THIS_JOB}", ("logistics", "comfortable_remote")),
    (rf"{_READY} {_WORK}hybrid{_JOB_NOUN}{_THIS_JOB}", ("logistics", "comfortable_hybrid")),
    (rf"{_READY} (?:work(?:ing)? )?(?:onsite|(?:in|from|at) (?:our )?(?:(?P<places>{_CITY}) )?office|in onsite)"
     rf"{_JOB_NOUN}(?: (?:in|at|from) (?P<places2>{_PLACES}))?{_THIS_JOB}", ("logistics", "comfortable_onsite")),
    (rf"location of this job will be (?P<places>{_PLACES}) 5 days work from office are you ok(?:ay)? with this", ("logistics", "comfortable_onsite")),
    # permission to work
    (rf"(?:(?:do|will|would) you )?{_NOW}(?:require|need) (?:{_SPONSOR}){_IN_COUNTRY}(?: eg h1b(?: visa(?: status)?)?)?{_WHEN}|{_SPONSOR} (?:required|needed)", ("logistics", "require_visa_sponsorship")),
    (rf"(?:are you |i am )?{_ALLOWED} to work{_IN_COUNTRY}(?: for any employer)?|"
     r"do you have (?:legal )?(?:right|authorization|permission) to work(?: in (?P<country2>india|usa))?|"
     r"(?:right to work|work authorization)(?: in (?P<country3>india|usa))", ("logistics", "work_authorization_india")),
    (rf"(?:are you {_ALLOWED} to|(?:can|could) you(?: legally)?) work(?: in (?P<country>india|usa))? without (?:needing |requiring )?{_SPONSOR}"
     r"(?: in (?P<country2>india|usa))?", ("logistics", "works_without_sponsorship")),
    # education
    (r"(?:(?:undergraduate|graduation) )?(?:university|college|institution|institute|university (?:or )?college|college (?:or )?university|"
     r"college institution|university institution)(?: name)?(?: attended)?|name of (?:university|college|institution)|"
     r"(?:which |what )?(?:university|college) did you (?:attend|graduate from)", ("education", "institution")),
    # "Course" alone is the degree (B.Tech, B.Sc) on Indian forms, so it is not here.
    (r"(?:(?:relevant|professional|any) )*(?:certifications?|courses|certifications? (?:or |and )?courses?|courses? (?:or |and )?certifications?)"
     r"(?: completed)?|certifications? do you (?:have|hold)", ("education", "certifications")),
    (rf"(?:have you |i have )?(?:already )?(?:completed|finished) {_GRADUATION}(?: in {_YEARS_LIST})?|"
     rf"have you (?:already )?graduated(?: in (?P<years2>{_YEAR}(?:(?: or| and| to)? {_YEAR})*))?|are you (?:already )?(?:graduate|graduated)|"
     rf"(?:are you |did you )(?:(?:recent |fresh )?(?:fresher|graduate) )?(?:from |of |in )?(?P<years3>{_YEAR}(?:(?: or| and| to)? {_YEAR})*)"
     r"(?: (?:batch|passout|graduate|batch graduate|graduating batch))?", ("education", "graduated")),
    (r"(?:(?:graduation|degree|undergraduate) )?(?:branch|specialization|specialisation|major|stream|field)(?: of study)?|"
     r"area of study|branch (?:or )?(?:stream|specialization)", ("education", "branch_of_study")),
    (r"(?:years of (?:passing |completing )?graduation|graduation (?:passing |completion )?years|years of (?:graduation|passing|passout)(?: (?:graduation|degree|college))?|"
     r"passing years|passout years|passout|(?:highest )?(?:degree|qualification|graduation|college) (?:passing|completion|passout) years|"
     r"when did you (?:graduate|complete (?:graduation|degree))|"
     r"(?:which |what )?years (?:did you graduate|did you complete (?:graduation|degree)|you graduated))(?: or equivalent| yyyy)?", ("education", "graduation_year")),
    (r"(?:highest )?(?:level of )?(?:(?:educational|academic|education) )?(?:qualification|degree|education|education level|educational level)"
     r"(?: name)?(?: (?:completed|obtained|attained|earned|achieved|held))?|"
     r"(?:which |what )?(?:highest )?degree (?:do you (?:have|hold)|have you (?:completed|earned))", ("education", "highest_degree")),
    # yourself and this application
    (r"(?:are you )?fresher", ("experience", "is_fresher")),
    (r"date of birth(?: dd mm yyyy)?|dob(?: dd mm yyyy)?|birth ?date", ("personal", "date_of_birth")),
    (r"how (?:did|do) you (?:first )?(?:hear|know|learn|find out|come to know) about (?:us|this company|"
     r"(?:this |our )?(?:job|role|position|opening|vacancy|job vacancy|job opening|opportunity|company))|"
     r"where did you (?:first )?(?:hear|learn) about (?:us|this company|(?:this |our )?(?:job|role|position|opening|vacancy|opportunity|company))",
     ("logistics", "application_source")),
    (r"(?:which |what )?(?:position|role|job|post|job title|position title|job position)(?: (?:are you|you are|being))? (?:applied|applying) for",
     ("job", "title")),
    (rf"{_READY} (?:commit to {_COUNTED} years|(?:(?:sign|signing|work for|work under|working under|accept|with|for) )?"
     rf"(?:{_COUNTED.replace('count', 'count2')} years (?:s )?{_BOND}|{_BOND} of {_COUNTED.replace('count', 'count3')} years))(?: with (?:us|company))?",
     ("logistics", "accept_service_agreement_up_to_years")),
]
_COMPILED = [(re.compile(pattern), pair) for pattern, pair in _TOPICS]
_COUNT_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}


def _years_named(text: str) -> tuple[int, ...]:
    """'2025 or 2026' names two years, '2023 to 2026' four."""
    years: list[int] = []
    for first, last in re.findall(rf"({_YEAR})(?: to ({_YEAR}))?", text):
        years += range(int(first), int(last or first) + 1)
    return tuple(years)


def places_in(text: str) -> tuple[str, ...]:
    return tuple(re.findall(rf"\b{_CITY}\b", text or ""))


# ---- how long you have worked

_FULL_TIME = r"(?:fulltime|formal|corporate|professional|permanent|salaried|employment)"
_FREELANCE = r"(?:freelanc(?:e|er|ing)|self employ(?:ed|ment)|contract(?:or|ual|ing)?)"
_KIND = rf"(?:{_FULL_TIME}|{_FREELANCE})"
_ADJ = r"(?:total|overall|relevant|work|working|job|additional|prior|previous|hands on)"
_SPAN = r"(?:years and months|years|months)"
_EXP = rf"(?:(?:{_ADJ}|{_KIND}|and|or) )*(?:experience|exp)"
_HAVE = r"(?: (?:do you (?:currently )?have|have you (?:got|had)|you have|do you possess|you possess))"
_COUNT = r"(?:(?:how many|number of|total|overall|additional|relevant) )*"
_IN_ALL = r"(?: (?:in total|overall|till date|to date|so far))?"
_LEFT_OUT = (
    r"(?:(?:do )?not (?:include|including|count|counting|consider|considering|add)|excluding|exclude|without|except)(?: (?:counting|including))?"
    rf"(?: any)? (?P<out{{}}>{_KIND})(?: (?:work|experience|years|projects?))*"
)
_ALSO = rf"including(?: any)? (?P<also>{_KIND})(?: (?:work|experience|years|projects?))*"
_EXPERIENCE_RE = re.compile(
    rf"(?:{_LEFT_OUT.format(1)} )?(?:"
    rf"{_COUNT}{_SPAN}(?: of)? {_EXP}{_HAVE}?|"
    rf"(?:how much )?{_EXP}(?: (?:in )?(?:number of |total )?{_SPAN})?{_HAVE}?(?: in {_SPAN})?|"
    rf"(?P<yes_no>do you have (?:any )?{_EXP})|"
    rf"how (?:many {_SPAN}|long) have you (?:been )?(?:worked|working|employed|{_FREELANCE}|(?:worked|working) (?:as )?{_KIND})"
    rf"){_IN_ALL}(?: (?:{_LEFT_OUT.format(2)}|{_ALSO}))?"
)
_SKILL_RES = [
    re.compile(pattern)
    for pattern in (
        rf"{_COUNT}years(?: of)? (?:{_ADJ} )*(?:experience|exp){_HAVE}? (?:in|with|using|of|on) (?P<skill>.+?){_HAVE}?",
        rf"{_COUNT}years(?: of)? (?:hands on )?(?P<skill>.+?) (?:experience|exp){_HAVE}?",
        rf"how much (?:{_ADJ} )*experience{_HAVE} (?:in|with|using|of) (?P<skill>.+?)(?: in years)?",
        r"(?:hands on )?(?:experience|exp) (?:in|with) (?P<skill>.+?) (?:in )?years",
        r"(?P<skill>.+?) (?:experience|exp) (?:in )?years",
        r"how (?:many years|long) have you (?:worked with|worked in|been working with|been working in|used|been using|coded in) (?P<skill>.+)",
    )
]
# No full-time work at all means none with any one skill either, whatever the skill is.
_AT_LEAST = rf"do you have (?:(?:at least|minimum|minimum of|(?P<over>more than|over)) )?{_COUNTED} (?:plus )?years(?: of)?"
_ENOUGH_YEARS_RES = [
    re.compile(rf"{_AT_LEAST} (?:{_ADJ} )*(?:experience|exp) (?:in|with|using|of) (?P<skill>.+)"),
    re.compile(rf"{_AT_LEAST} (?:hands on )?(?P<skill>.+?) (?:experience|exp)"),
]
_FULL_TIME_SKILL_RE = re.compile(
    rf"{_COUNT}{_SPAN}(?: of)? (?:{_ADJ} )*fulltime (?:(?:{_ADJ} )*experience|work|employment){_HAVE}? (?:in|with|as|using) (?P<skill>.+?){_HAVE}?|"
    r"how many years have you worked (?:fulltime (?:as|in|with)|as fulltime) (?P<skill2>.+)"
)
_MORE_THAN_A_SKILL_RE = re.compile(rf"\b(?:and|or|not|non|no|including|excluding|plus|parttime|intern\w*|other|without|except|{_FREELANCE})\b")


def _kinds(text: str) -> str:
    full_time, freelance = bool(re.search(rf"\b{_FULL_TIME}\b", text)), bool(re.search(rf"\b{_FREELANCE}\b", text))
    return "both" if full_time and freelance else "full_time" if full_time else "freelance" if freelance else ""


def _skill_name(text: str) -> str:
    return re.sub(r" (?:programming(?: language)?|language)$", "", text)


def _count(word: str) -> int:
    return _COUNT_WORDS.get(word) or int(word)


def _read_experience(core: str) -> Reading | None:
    m = _EXPERIENCE_RE.fullmatch(core)
    if m:
        out = m.group("out1") or m.group("out2")
        kind = _kinds(core)
        if out:
            asked = _kinds(core.replace(out, " "))
            kind = "freelance" if _kinds(out) == "full_time" else "full_time"
            if asked and asked != kind:
                return None
        elif m.group("also"):
            kind = "both"
        key = f"{kind}_years" if kind in ("full_time", "freelance") else "relevant_years" if "relevant" in core else "total_years"
        return Reading("experience", key, kind=kind, yes_no=bool(m.group("yes_no")))
    m = _FULL_TIME_SKILL_RE.fullmatch(core)
    if m:
        skill = m.group("skill") or m.group("skill2")
        return None if _MORE_THAN_A_SKILL_RE.search(skill) else Reading("experience", "full_time_years", skill=skill, kind="full_time")
    for pattern in _ENOUGH_YEARS_RES:
        m = pattern.fullmatch(core)
        if m:
            skill, kind = _skill_name(m.group("skill")), "more" if m.group("over") else ""
            if _MORE_THAN_A_SKILL_RE.search(skill) or _kinds(skill):
                return None
            return Reading("experience", "skill_years", years=(_count(m.group("count")),), skill=skill, kind=kind, yes_no=True)
    for pattern in _SKILL_RES:
        m = pattern.fullmatch(core)
        if m:
            return Reading("experience", "skill_years", skill=_skill_name(m.group("skill")))
    return None


# ---- pay and marks: every word must be on the list, in any order

_PAY_NOUNS = words("ctc salary compensation pay package remuneration")
_PAY_WORDS = _PAY_NOUNS | words(
    "current present expected expect expectation expectations requirement requirements desired annual annually yearly monthly gross total fixed base net in hand take "
    "home range per annum years months p m pa pm of as for this role position job is are s what do you to be and full amount number numeric "
    "only figures digits numbers lpa lakhs lakh lacs lac inr rupees rs indian usd usa dollar dollars eur euros gbp hour hourly day daily "
    "week weekly"
)


def _read_pay(core: str) -> Reading | None:
    text = re.sub(r"\bcost to company\b", "ctc", re.sub(r"\b(?:at|in|with) (?:current|present) (?:company|job|employer)\b", " ", core))
    said = set(text.split())
    if not said & _PAY_NOUNS or not said <= _PAY_WORDS:
        return None
    current = bool(said & {"current", "present"})
    if not current and not re.search(r"\b(?:expect\w*|desired|requirements?)\b", text):
        return None
    in_rupees = said & {"inr", "rupees", "rs", "annum", "annual", "annually", "yearly"} and not said & {"lpa", "lakhs", "lakh", "lacs", "lac"}
    return Reading("compensation", f"{'current' if current else 'expected'}_ctc_{'inr' if in_rupees else 'lpa'}")


_MARK_NOUNS = words("percentage percent marks aggregate score cgpa gpa")
_MARK_WORDS = _MARK_NOUNS | words("in of obtained secured scored overall final class std standard grade board exam examination")
_LEVELS = {
    "tenth": words("10th tenth ssc sslc matric matriculation secondary"),
    "twelfth": words("12th twelfth hsc intermediate"),
    "degree": words("graduation graduate degree bsc bs bachelor bachelors s college university ug undergraduate"),
}


def _read_marks(core: str) -> Reading | None:
    text = re.sub(r"\b(?:senior|higher) secondary\b", "12th", core)
    text = re.sub(r"\b(class|std|standard|grade) (10|12|x|xii)\b", lambda m: f"{m[1]} {'10th' if m[2] in ('10', 'x') else '12th'}", text)
    said = set(re.sub(r"\bb sc\b", "bsc", text).split())
    if not said & _MARK_NOUNS or not said <= _MARK_WORDS.union(*_LEVELS.values()):
        return None
    levels = [name for name, names in _LEVELS.items() if said & names]
    points, percent = bool(said & {"cgpa", "gpa"}), bool(said & {"percentage", "percent"})
    if points and not percent and levels in ([], ["degree"]):
        return Reading("education", "graduation_cgpa")  # a CGPA is never converted to a percentage
    if len(levels) == 1 and levels[0] != "degree" and (percent or not points):
        return Reading("education", f"{levels[0]}_percentage")
    return None


_HAVE_LINK_RE = re.compile(r"do you have (?:personal |own )?(?P<site>linkedin|github|portfolio|website)(?: (?:profile|account|page|website|site|link|url))?")


def read_question(question: str, company: str = "") -> Reading | None:
    """The one saved fact this question asks for, or None when any part of it is not understood."""
    core = question_core(question)
    if company and plain_words(company):
        core = re.sub(rf" about {re.escape(plain_words(company))}$", " about this company", core)
    for pattern, (section, key) in _COMPILED:
        m = pattern.fullmatch(core)
        if not m:
            continue
        said = {name.rstrip("23"): value for name, value in m.groupdict().items() if value}
        country = "usa" if "h1b" in core else said.get("country", "")
        if country == "usa":
            key = _US_KEYS[key]
        count = said.get("count", "")
        years = (_count(count),) if count else _years_named(said.get("years", ""))
        if said.get("unit"):  # "within 2 weeks" and "within a month" are kept as days
            years = ((years or (1,))[0] * {"d": 1, "w": 7, "m": 30}[said["unit"][0]],)
        kind = "fresher" if key == "graduated" and "fresher" in core.split() else ""
        return Reading(section, key, places=places_in(said.get("places", "")), years=years, kind=kind, country=country)
    m = _HAVE_LINK_RE.fullmatch(core)
    if m:
        name = m.group("site")
        return Reading("personal", f"{name if name in ('linkedin', 'github') else 'portfolio'}_url", yes_no=True)
    return _read_pay(core) or _read_marks(core) or _read_experience(core)


# ---- where you live, as a yes/no question

_RESIDENCE_RE = re.compile(
    rf"(?:are you|do you|i am)(?: (?:currently|presently|already))? {_LIVE}(?: (?:currently|presently))? in "
    rf"(?P<places>(?:{_CITY}|{_ABROAD_PLACES}|delhi ncr)(?: (?:or )?(?:{_CITY}|{_ABROAD_PLACES}))*){_AREA}"
)


def read_residence(question: str) -> tuple[str, ...]:
    """The places in 'Are you based in Noida or Ghaziabad?'; () when it is another question or names an unknown place."""
    m = _RESIDENCE_RE.fullmatch(question_core(question))
    return tuple(re.findall(rf"\b(?:{_CITY}|{_ABROAD_PLACES})\b", m.group("places"))) if m else ()
