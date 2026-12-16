"""Synthetic dataset generator for CVs, JDs, candidate feedback, and skill pairs.

All generated records are 100% synthetic and anonymised (no real names or PII).
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from .config import (
    CVS_PER_FAMILY,
    DATA_DIR,
    JOB_FAMILIES,
    NUM_FEEDBACK_TEXTS,
    RANDOM_SEED,
    set_all_seeds,
)

# Core and secondary skill pools per job family (with realistic surface variants)
FAMILY_SKILLS: Dict[str, Dict[str, List[str]]] = {
    "Data Science": {
        "core": [
            "Python", "Python3", "Py", "scikit-learn", "sklearn", "pandas",
            "NumPy", "PyTorch", "TensorFlow", "SQL", "MySQL", "PostgreSQL",
            "Machine Learning", "Statistical Modeling", "NLP", "Feature Engineering",
            "A/B Testing", "Data Visualization", "Matplotlib", "Jupyter",
        ],
        "secondary": [
            "Docker", "Git", "Apache Spark", "AWS", "Tableau", "R", "Keras",
        ],
        "roles": [
            "Data Scientist", "Machine Learning Scientist", "Applied AI Researcher",
            "Quantitative Analyst",
        ],
        "tasks": [
            "developed predictive churn and propensity models using gradient boosting and neural networks",
            "designed controlled A/B experiments and analysed Bayesian hypothesis tests for product launches",
            "built NLP text classification and topic-modelling pipelines on customer support logs",
            "engineered temporal features from transactional tables to improve forecasting RMSE by 14%",
            "collaborated with product and engineering teams to deploy scoring models via REST APIs",
            "performed exploratory data analysis and presented statistical insights to executive stakeholders",
        ],
        "degrees": [
            "MSc Data Science", "MSc Statistics", "BSc Mathematics and Computer Science",
            "MSc Artificial Intelligence", "PhD Computational Physics",
        ],
    },
    "Software Engineering": {
        "core": [
            "Java", "Python", "Python3", "C++", "Go", "REST API", "Microservices",
            "Git", "Docker", "PostgreSQL", "SQL", "Unit Testing", "System Design",
            "Spring Boot", "FastAPI", "Algorithms", "Data Structures", "Redis",
        ],
        "secondary": [
            "Kubernetes", "AWS", "TypeScript", "CI/CD", "Kafka", "Linux",
        ],
        "roles": [
            "Software Engineer", "Backend Developer", "Systems Engineer",
            "Full-Stack Engineer",
        ],
        "tasks": [
            "architected low-latency microservices handling 12,000 requests per second",
            "refactored legacy monolithic modules into clean domain-driven services with 90% test coverage",
            "implemented distributed caching with Redis and asynchronous job queues",
            "optimised SQL queries and database indexes, reducing p99 API latency by 38%",
            "led code reviews, mentored junior developers, and established automated CI pipelines",
            "built fault-tolerant payment and notification workflows with idempotency guarantees",
        ],
        "degrees": [
            "BSc Computer Science", "BEng Software Engineering", "MSc Computer Science",
            "BSc Information Technology",
        ],
    },
    "DevOps & Cloud": {
        "core": [
            "AWS", "Azure", "GCP", "Kubernetes", "K8s", "Docker", "Terraform",
            "CI/CD", "GitHub Actions", "Jenkins", "Linux", "Bash", "Ansible",
            "Prometheus", "Grafana", "Infrastructure as Code", "Networking",
        ],
        "secondary": [
            "Python", "Go", "Git", "Helm", "Nginx", "Vault",
        ],
        "roles": [
            "DevOps Engineer", "Site Reliability Engineer", "Cloud Platform Engineer",
            "Infrastructure Engineer",
        ],
        "tasks": [
            "automated multi-region cloud infrastructure provisioning using Terraform and Ansible",
            "managed production Kubernetes clusters with auto-scaling, ingress routing, and zero-downtime rollouts",
            "built observability dashboards and alerting rules in Prometheus and Grafana",
            "reduced deployment lead time from 4 hours to 12 minutes via GitHub Actions CI/CD",
            "conducted blameless post-mortems and improved service SLA from 99.5% to 99.95%",
            "hardened IAM policies, VPC subnets, and container image scanning in build pipelines",
        ],
        "degrees": [
            "BSc Computer Systems", "BSc Network Engineering", "MSc Cloud Computing",
            "BEng Computer Engineering",
        ],
    },
    "Cybersecurity": {
        "core": [
            "Network Security", "Penetration Testing", "SIEM", "Splunk", "SOC",
            "Incident Response", "Vulnerability Assessment", "OWASP", "Firewall",
            "IAM", "Cryptography", "Threat Modeling", "ISO 27001", "Linux", "Wireshark",
        ],
        "secondary": [
            "Python", "Bash", "AWS", "Terraform", "Docker", "MITRE ATT&CK",
        ],
        "roles": [
            "Security Analyst", "Cybersecurity Engineer", "Penetration Tester",
            "SOC Lead",
        ],
        "tasks": [
            "triaged security alerts in Splunk SIEM and led end-to-end incident response investigations",
            "executed web application and API penetration tests aligned with OWASP Top 10",
            "conducted threat modelling workshops and security architecture reviews for cloud releases",
            "automated vulnerability scanning and patch compliance reporting across 800+ endpoints",
            "implemented zero-trust IAM controls and rotated secrets across production environments",
            "authored ISO 27001 audit evidence and ran phishing simulation training",
        ],
        "degrees": [
            "MSc Cybersecurity", "BSc Information Security", "BSc Computer Science",
            "MSc Digital Forensics",
        ],
    },
    "Product Management": {
        "core": [
            "Product Strategy", "Roadmapping", "Agile", "Scrum", "Jira",
            "User Research", "A/B Testing", "Stakeholder Management", "KPIs",
            "OKRs", "Backlog Prioritization", "SQL", "Go-to-Market", "PRD",
        ],
        "secondary": [
            "Figma", "Tableau", "Python", "Customer Discovery", "Wireframing",
        ],
        "roles": [
            "Product Manager", "Technical Product Manager", "Associate Product Manager",
            "Lead Product Owner",
        ],
        "tasks": [
            "defined quarterly product roadmaps and OKRs aligned with revenue and retention targets",
            "conducted 40+ qualitative user interviews and synthesised findings into PRDs",
            "prioritised engineering backlogs in Jira using RICE scoring and sprint velocity metrics",
            "partnered with design and data teams to run funnel experiments, lifting activation by 18%",
            "coordinated cross-functional go-to-market launches across marketing, sales, and support",
            "analysed cohort retention and feature adoption using SQL and product analytics dashboards",
        ],
        "degrees": [
            "MBA", "MSc Management and Strategy", "BSc Business Informatics",
            "BSc Economics", "MSc Human-Computer Interaction",
        ],
    },
    "Data Engineering": {
        "core": [
            "Python", "Python3", "SQL", "PostgreSQL", "MySQL", "Apache Spark",
            "PySpark", "Airflow", "ETL", "ELT", "Kafka", "Snowflake", "dbt",
            "Data Warehousing", "Data Modeling", "BigQuery",
        ],
        "secondary": [
            "AWS", "Docker", "Git", "Terraform", "Scala", "Linux",
        ],
        "roles": [
            "Data Engineer", "Analytics Engineer", "Big Data Developer",
            "Data Platform Engineer",
        ],
        "tasks": [
            "designed scalable ETL and ELT pipelines ingesting 2TB of daily event data into Snowflake",
            "orchestrated batch and streaming workflows with Apache Airflow and Kafka",
            "built modular dbt transformations with automated schema and freshness tests",
            "optimised PySpark jobs by tuning partitioning and broadcast joins, cutting runtime by 50%",
            "implemented dimensional star-schema data marts for finance and growth analytics",
            "enforced data quality SLAs and lineage tracking across upstream microservices",
        ],
        "degrees": [
            "MSc Data Engineering", "BSc Computer Science", "MSc Big Data Analytics",
            "BEng Information Systems",
        ],
    },
    "Frontend & UI/UX": {
        "core": [
            "JavaScript", "JS", "TypeScript", "TS", "React", "HTML5", "CSS3",
            "Tailwind CSS", "Figma", "UI/UX Design", "Accessibility", "WCAG",
            "Responsive Design", "Redux", "Next.js", "Jest",
        ],
        "secondary": [
            "Git", "REST API", "GraphQL", "Node.js", "Webpack", "Storybook",
        ],
        "roles": [
            "Frontend Engineer", "UI/UX Developer", "React Developer",
            "Design Systems Engineer",
        ],
        "tasks": [
            "built accessible, responsive React and TypeScript web applications following WCAG 2.1 AA",
            "created a reusable component library and design tokens in Figma and Storybook",
            "optimised Core Web Vitals, reducing Largest Contentful Paint by 42%",
            "integrated GraphQL and REST APIs with optimistic UI updates and client-side caching",
            "wrote unit and integration tests using Jest and React Testing Library",
            "collaborated closely with product designers to translate wireframes into pixel-accurate interfaces",
        ],
        "degrees": [
            "BSc Web Engineering", "MSc Human-Computer Interaction", "BSc Computer Science",
            "BA Digital Media and Design",
        ],
    },
}

SENIORITY_LEVELS = ["Junior", "Mid-level", "Senior", "Lead"]
UNIVERSITIES = [
    "University of Manchester", "University of Edinburgh", "TU Munich",
    "University of Bristol", "University of Leeds", "Delft University of Technology",
    "University of Glasgow", "University of Warwick",
]
INDUSTRIES = [
    "fintech", "e-commerce", "healthtech", "SaaS", "logistics", "media", "telecom",
]


def _pick_skills(family: str, rng: random.Random) -> List[str]:
    pool = FAMILY_SKILLS[family]
    n_core = rng.randint(6, 10)
    n_sec = rng.randint(1, 4)
    chosen = rng.sample(pool["core"], min(n_core, len(pool["core"])))
    chosen += rng.sample(pool["secondary"], min(n_sec, len(pool["secondary"])))
    # Inject occasional cross-family overlap (10% chance of 1-2 skills from another family)
    if rng.random() < 0.25:
        other_fam = rng.choice([f for f in JOB_FAMILIES if f != family])
        chosen += rng.sample(FAMILY_SKILLS[other_fam]["core"], 2)
    # Deduplicate preserving order
    seen = set()
    unique = []
    for s in chosen:
        if s not in seen:
            seen.add(s)
            unique.append(s)
    return unique


def generate_cvs(seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Generate 420 synthetic, anonymised CVs across 7 job families."""
    rng = random.Random(seed)
    records = []
    cand_idx = 1

    for family in JOB_FAMILIES:
        meta = FAMILY_SKILLS[family]
        for _ in range(CVS_PER_FAMILY):
            cand_id = f"CAND_{cand_idx:04d}"
            cand_idx += 1

            seniority = rng.choice(SENIORITY_LEVELS)
            years = {
                "Junior": rng.randint(1, 2),
                "Mid-level": rng.randint(3, 5),
                "Senior": rng.randint(6, 9),
                "Lead": rng.randint(8, 12),
            }[seniority]
            role = rng.choice(meta["roles"])
            industry = rng.choice(INDUSTRIES)
            skills = _pick_skills(family, rng)
            tasks = rng.sample(meta["tasks"], rng.randint(3, 4))
            degree = rng.choice(meta["degrees"])
            uni = rng.choice(UNIVERSITIES)
            grad_year = 2026 - years - rng.randint(0, 2)

            summary = (
                f"{seniority} {role} with {years} years of experience in {industry}. "
                f"Focused on delivering reliable, measurable outcomes using {', '.join(skills[:4])}."
            )
            skills_sec = ", ".join(skills)
            exp_sec = (
                f"{seniority} {role} ({years} yrs, {industry} sector): "
                + "; ".join(tasks)
                + "."
            )
            edu_sec = f"{degree}, {uni} ({grad_year})."

            full_text = (
                f"SUMMARY: {summary}\n"
                f"SKILLS: {skills_sec}\n"
                f"EXPERIENCE: {exp_sec}\n"
                f"EDUCATION: {edu_sec}"
            )

            records.append({
                "candidate_id": cand_id,
                "job_family": family,
                "seniority": seniority,
                "years_experience": years,
                "summary_text": summary,
                "skills_text": skills_sec,
                "experience_text": exp_sec,
                "education_text": edu_sec,
                "full_text": full_text,
            })

    df = pd.DataFrame(records)
    return df


def generate_jds() -> pd.DataFrame:
    """Create 7 realistic Job Descriptions (220-320 words each), one per job family."""
    jd_specs = [
        (
            "JD_01",
            "Data Science",
            "Senior Data Scientist",
            "Python, scikit-learn, pandas, NumPy, PyTorch, SQL, PostgreSQL, Machine Learning, NLP, A/B Testing, Statistical Modeling, Feature Engineering, Git, Docker",
            """We are seeking a Senior Data Scientist to join our core Applied Machine Learning team and drive data-informed decision-making across our recruitment and marketplace products. In this role, you will own the full lifecycle of predictive and natural language processing models, from problem formulation and feature engineering through offline validation, A/B experimentation, and production monitoring. You will work closely with product managers, data engineers, and backend software engineers to translate ambiguous business questions into rigorous statistical and machine learning solutions.

Key Responsibilities:
You will design, train, and evaluate supervised and unsupervised models using Python, scikit-learn, pandas, NumPy, and PyTorch. A major focus will be building text classification, information retrieval, and ranking pipelines for candidate-job matching and user feedback analysis. You will write clean, reproducible SQL and PostgreSQL queries to extract training datasets, perform statistical modeling and error analysis, and communicate model limitations clearly to non-technical stakeholders. You will also design online A/B tests, define guard-rail metrics, and mentor junior data scientists on experimental hygiene and code quality using Git and Docker.

Required Qualifications:
Applicants should hold a BSc or MSc in Data Science, Statistics, Computer Science, or a quantitative field, with at least four years of industry experience. Strong proficiency in Python, SQL, scikit-learn, feature engineering, and statistical modeling is essential. Experience with NLP, PyTorch or TensorFlow, and A/B testing in production environments is highly valued. Clear written communication and a commitment to honest, reproducible evaluation are required.""",
            "MSc or BSc in Data Science, Statistics, or Computer Science; 4+ years experience.",
        ),
        (
            "JD_02",
            "Software Engineering",
            "Senior Backend Software Engineer",
            "Java, Python, Go, REST API, Microservices, Git, Docker, PostgreSQL, SQL, Unit Testing, System Design, Spring Boot, FastAPI, Redis, CI/CD",
            """We are looking for a Senior Backend Software Engineer to architect, build, and scale the core distributed services powering our high-traffic platform. You will join a collaborative engineering squad responsible for low-latency APIs, resilient data persistence, and asynchronous event processing. Our engineering culture values clean abstractions, thorough automated testing, pragmatic system design, and continuous delivery.

Key Responsibilities:
You will design and implement fault-tolerant microservices and REST APIs in Java (Spring Boot), Python (FastAPI), or Go. You will model relational schemas in PostgreSQL, tune complex SQL queries, and leverage Redis for distributed caching and rate limiting. You will write comprehensive unit and integration tests, participate constructively in peer code reviews, and maintain automated CI/CD pipelines with Docker and Git. You will also diagnose production bottlenecks, reduce tail latency, and mentor mid-level engineers on maintainable architecture and operational excellence.

Required Qualifications:
Candidates should have a degree in Computer Science or Software Engineering and four or more years of backend development experience. Deep familiarity with Java or Python, relational databases (SQL/PostgreSQL), microservices, system design, and automated unit testing is required. Experience with Docker, Redis, and cloud-native observability tools is a strong plus. You should be comfortable owning services end-to-end from design documents to production operations.""",
            "BSc/MSc in Computer Science or Software Engineering; 4+ years backend experience.",
        ),
        (
            "JD_03",
            "DevOps & Cloud",
            "Cloud Platform & DevOps Engineer",
            "AWS, Kubernetes, K8s, Docker, Terraform, CI/CD, GitHub Actions, Linux, Bash, Ansible, Prometheus, Grafana, Infrastructure as Code, Networking, Git",
            """Our Platform Infrastructure team is hiring a Cloud Platform and DevOps Engineer to automate, secure, and scale our multi-region cloud environments. You will enable product engineering teams to ship software safely and rapidly by providing self-service infrastructure, reliable Kubernetes orchestration, and end-to-end observability.

Key Responsibilities:
You will author modular Infrastructure as Code using Terraform and Ansible to provision AWS networking, compute, and managed database resources. You will operate production Kubernetes (K8s) and Docker workloads, implementing automated rollouts, horizontal pod autoscaling, and ingress security. You will build and maintain CI/CD pipelines using GitHub Actions and Jenkins, enforce container scanning and IAM least-privilege policies, and develop monitoring dashboards and SLO alerts in Prometheus and Grafana. Scripting routine automation in Bash or Python on Linux systems is a daily part of the role, alongside participating in an on-call rotation and leading blameless post-mortems.

Required Qualifications:
We expect a background in Computer Systems, Network Engineering, or equivalent practical experience, with three to six years in DevOps or Site Reliability Engineering. Proven hands-on expertise with AWS, Kubernetes, Docker, Terraform, Linux, CI/CD, and Prometheus/Grafana is required. Strong troubleshooting skills across TCP/IP networking, DNS, and distributed systems are essential.""",
            "BSc in Computer Systems or equivalent; 3-6 years DevOps/SRE experience.",
        ),
        (
            "JD_04",
            "Cybersecurity",
            "Cybersecurity & Incident Response Engineer",
            "Network Security, Penetration Testing, SIEM, Splunk, SOC, Incident Response, Vulnerability Assessment, OWASP, Firewall, IAM, Cryptography, Threat Modeling, ISO 27001, Linux, Wireshark",
            """We are recruiting a Cybersecurity and Incident Response Engineer to strengthen our defensive security posture, protect customer data, and guide engineering teams on secure software development. You will sit within our Security Operations and Application Security function, balancing proactive threat hunting with hands-on vulnerability management and architectural reviews.

Key Responsibilities:
You will monitor and triage security telemetry in our Splunk SIEM, lead incident response investigations, and perform packet and log analysis using Wireshark and Linux command-line utilities. You will conduct regular penetration testing and vulnerability assessments against web applications and APIs in accordance with OWASP guidelines. In addition, you will partner with engineering squads on threat modeling, IAM access reviews, firewall rule governance, and applied cryptography standards. You will also maintain compliance documentation for ISO 27001 audits and automate recurring security checks using Python or Bash.

Required Qualifications:
Applicants should hold a degree in Cybersecurity, Information Security, or Computer Science, with three or more years in a SOC, incident response, or application security role. Demonstrated knowledge of SIEM platforms (Splunk), OWASP Top 10, network security, IAM, threat modeling, and ISO 27001 controls is required. Industry certifications and scripting proficiency in Python are advantageous.""",
            "MSc/BSc in Cybersecurity or Information Security; 3+ years security experience.",
        ),
        (
            "JD_05",
            "Product Management",
            "Technical Product Manager",
            "Product Strategy, Roadmapping, Agile, Scrum, Jira, User Research, A/B Testing, Stakeholder Management, KPIs, OKRs, Backlog Prioritization, SQL, Go-to-Market, PRD",
            """We are seeking a Technical Product Manager to define the vision, strategy, and execution roadmap for our core workflow automation suite. Working at the intersection of customers, UX design, data science, and engineering, you will turn deep user empathy and quantitative analysis into high-impact product launches.

Key Responsibilities:
You will own the quarterly product strategy and OKRs, maintain a clearly prioritised Agile/Scrum backlog in Jira, and author crisp Product Requirements Documents (PRDs). You will conduct structured user research interviews, analyse product funnels with SQL and A/B testing results, and track key performance indicators (KPIs) to measure feature adoption and retention. You will align cross-functional stakeholders across engineering, design, marketing, and customer success, and orchestrate go-to-market readiness for major releases.

Required Qualifications:
Ideal candidates bring an MBA, Business Informatics, or technical degree along with three to six years of product management experience in a B2B or SaaS environment. You must demonstrate strong command of roadmapping, backlog prioritization, stakeholder management, user research, and data-driven experimentation (SQL and A/B testing). Familiarity with Figma wireframing and Agile delivery ceremonies is expected.""",
            "MBA or BSc in Business Informatics/CS; 3-6 years product management experience.",
        ),
        (
            "JD_06",
            "Data Engineering",
            "Senior Data Engineer",
            "Python, SQL, PostgreSQL, MySQL, Apache Spark, PySpark, Airflow, ETL, ELT, Kafka, Snowflake, dbt, Data Warehousing, Data Modeling, AWS",
            """We are looking for a Senior Data Engineer to build reliable, high-throughput data pipelines and scalable analytical data warehouses that power both business intelligence and machine learning teams. You will own data ingestion, transformation, governance, and performance tuning across our modern data stack.

Key Responsibilities:
You will architect and maintain batch and streaming ETL/ELT pipelines using Python, Apache Spark (PySpark), Kafka, and Apache Airflow. You will design clean dimensional data models in Snowflake and PostgreSQL, write modular SQL transformations in dbt with automated data-quality tests, and optimise storage and query costs. You will collaborate with software engineers to define event schemas and with data scientists to serve curated feature tables with strict freshness SLAs. You will also manage containerized deployments with Docker and AWS infrastructure.

Required Qualifications:
Candidates should have a degree in Computer Science or Data Engineering and four or more years of hands-on data platform experience. Strong mastery of SQL, Python, PySpark/Apache Spark, Airflow, dbt, and cloud data warehousing (Snowflake or BigQuery) is essential. Experience with Kafka streaming, dimensional data modeling, and automated data testing is strongly preferred.""",
            "BSc/MSc in Computer Science or Data Engineering; 4+ years experience.",
        ),
        (
            "JD_07",
            "Frontend & UI/UX",
            "Senior Frontend & UI/UX Engineer",
            "JavaScript, TypeScript, React, HTML5, CSS3, Tailwind CSS, Figma, UI/UX Design, Accessibility, WCAG, Responsive Design, Redux, Next.js, Jest",
            """We are hiring a Senior Frontend and UI/UX Engineer to craft fast, accessible, and visually cohesive web applications for our recruitment platform. You will bridge design and engineering, evolving our component design system and delivering responsive interfaces that delight both candidates and recruiters.

Key Responsibilities:
You will develop modular, type-safe user interfaces using TypeScript, JavaScript, React, Next.js, HTML5, and Tailwind CSS. You will partner with product designers in Figma to translate prototypes into reusable components with strict adherence to WCAG accessibility standards and responsive design principles. You will manage application state cleanly with Redux or modern hooks, integrate REST and GraphQL APIs, optimise Core Web Vitals, and maintain high confidence through automated Jest unit and integration tests.

Required Qualifications:
Applicants should hold a degree in Computer Science, Web Engineering, or Human-Computer Interaction, with three or more years of modern frontend development experience. Deep expertise in JavaScript, TypeScript, React, CSS3/Tailwind CSS, accessibility (WCAG), and Jest testing is required. Experience with Figma design systems and Next.js server-side rendering is a strong plus.""",
            "BSc/MSc in CS, Web Engineering, or HCI; 3+ years frontend experience.",
        ),
    ]

    rows = []
    for jd_id, family, title, skills_txt, body_txt, edu_txt in jd_specs:
        full_text = (
            f"TITLE: {title}\n"
            f"SKILLS: {skills_txt}\n"
            f"EXPERIENCE: {body_txt}\n"
            f"EDUCATION: {edu_txt}"
        )
        rows.append({
            "jd_id": jd_id,
            "job_family": family,
            "title": title,
            "skills_text": skills_txt,
            "experience_text": body_txt,
            "education_text": edu_txt,
            "full_text": full_text,
            "word_count": len(full_text.split()),
        })
    return pd.DataFrame(rows)


def generate_feedback_texts(seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Generate 400 synthetic short candidate feedback texts (binary sentiment).

    Designed with ~68% positive / ~32% negative class imbalance, explicit negations,
    and short-text sparsity (4-18 words) to test C7 sentiment models honestly.
    """
    rng = random.Random(seed + 101)

    pos_templates = [
        "Very smooth application process and clear communication from the recruiter.",
        "Quick response after submitting my CV, interview scheduling was effortless.",
        "The recruiter was super helpful and answered all my questions promptly.",
        "Not bad at all, actually much faster than other platforms I tried.",
        "Great experience overall, transparent timeline and constructive feedback.",
        "Easy upload, no annoying duplicate forms to fill out.",
        "Loved how fast the hiring team got back to me with next steps.",
        "Friendly interviewer, respectful of my time, and clear role expectations.",
        "I didn't expect a reply so soon, pleasantly surprised by the speed.",
        "Well structured interview stages and zero technical glitches.",
        "Recruiter kept me informed at every stage, felt genuinely valued.",
        "Nothing to complain about, straightforward portal and polite staff.",
        "Clear job description and accurate match with what was discussed.",
        "Wasn't stressful at all, really supportive recruitment coordinator.",
        "Impressive turnaround time and thoughtful follow-up email.",
        "Simple, fast, and professional candidate experience.",
    ]

    neg_templates = [
        "Never heard back after completing the two-hour technical assessment.",
        "The recruiter wasn't helpful and gave vague answers about the role.",
        "Portal crashed twice when uploading my CV, very frustrating experience.",
        "No feedback given after final round interview, completely ghosted.",
        "Not worth the time, the job description did not match the interview.",
        "Application status stayed stuck on under review for six weeks.",
        "Wasn't impressed by the lack of communication or last-minute rescheduling.",
        "Confusing form fields and had to re-enter my entire work history.",
        "Interviewer showed up fifteen minutes late and seemed unprepared.",
        "Rejected automatically within five minutes with a generic template.",
        "Didn't receive any confirmation email or timeline update.",
        "Terrible communication, nobody replied to my follow-up messages.",
        "The process was not transparent and salary expectations were hidden.",
        "I wouldn't recommend applying here unless they fix their scheduling.",
        "Very slow response time and zero constructive feedback.",
        "Not a good experience, felt like my application went into a black hole.",
    ]

    modifiers_pos = ["", " Thank you!", " Highly recommend.", " 5/5.", " Appreciate it."]
    modifiers_neg = ["", " Very disappointing.", " Waste of time.", " Unacceptable.", ""]

    rows = []
    n_pos = int(NUM_FEEDBACK_TEXTS * 0.68)  # 272 positive
    n_neg = NUM_FEEDBACK_TEXTS - n_pos       # 128 negative

    for i in range(n_pos):
        base = rng.choice(pos_templates)
        mod = rng.choice(modifiers_pos)
        text = f"{base}{mod}".strip()
        rows.append({"feedback_id": f"FB_{i+1:04d}", "text": text, "label": 1})

    for j in range(n_neg):
        base = rng.choice(neg_templates)
        mod = rng.choice(modifiers_neg)
        text = f"{base}{mod}".strip()
        rows.append({"feedback_id": f"FB_{n_pos+j+1:04d}", "text": text, "label": 0})

    rng.shuffle(rows)
    return pd.DataFrame(rows)


def generate_hand_labelled_skill_pairs() -> pd.DataFrame:
    """Create 120 hand-labelled skill pairs (60 positive, 60 negative) for C3 evaluation."""
    positive_pairs: List[Tuple[str, str, str]] = [
        ("Python", "Python3", "version_variant"),
        ("Python", "Py", "abbreviation"),
        ("Python3", "Py", "abbreviation"),
        ("scikit-learn", "sklearn", "abbreviation"),
        ("scikit learn", "sklearn", "abbreviation"),
        ("SQL", "MySQL", "dialect_variant"),
        ("SQL", "PostgreSQL", "dialect_variant"),
        ("PostgreSQL", "Postgres", "abbreviation"),
        ("JavaScript", "JS", "abbreviation"),
        ("TypeScript", "TS", "abbreviation"),
        ("Kubernetes", "K8s", "abbreviation"),
        ("TensorFlow", "TF", "abbreviation"),
        ("TensorFlow", "Tensor Flow", "spacing_variant"),
        ("PyTorch", "Py Torch", "spacing_variant"),
        ("Machine Learning", "ML", "abbreviation"),
        ("Natural Language Processing", "NLP", "abbreviation"),
        ("Continuous Integration", "CI/CD", "related_abbrev"),
        ("Amazon Web Services", "AWS", "abbreviation"),
        ("Google Cloud Platform", "GCP", "abbreviation"),
        ("Microsoft Azure", "Azure", "short_form"),
        ("HTML5", "HTML", "version_variant"),
        ("CSS3", "CSS", "version_variant"),
        ("React", "React.js", "suffix_variant"),
        ("React.js", "ReactJS", "spacing_variant"),
        ("Node.js", "NodeJS", "spacing_variant"),
        ("Next.js", "NextJS", "spacing_variant"),
        ("Tailwind CSS", "Tailwind", "short_form"),
        ("Apache Spark", "Spark", "short_form"),
        ("Apache Airflow", "Airflow", "short_form"),
        ("PySpark", "Apache Spark", "ecosystem_variant"),
        ("GitHub Actions", "Github Action", "typo_singular"),
        ("A/B Testing", "AB Testing", "punctuation_variant"),
        ("UI/UX Design", "UI UX", "punctuation_variant"),
        ("Data Visualization", "Data Visualisation", "spelling_uk_us"),
        ("Threat Modeling", "Threat Modelling", "spelling_uk_us"),
        ("Backlog Prioritization", "Backlog Prioritisation", "spelling_uk_us"),
        ("Infrastructure as Code", "IaC", "abbreviation"),
        ("Identity and Access Management", "IAM", "abbreviation"),
        ("Security Operations Center", "SOC", "abbreviation"),
        ("Product Requirements Document", "PRD", "abbreviation"),
        ("Extract Transform Load", "ETL", "abbreviation"),
        ("Key Performance Indicators", "KPIs", "abbreviation"),
        ("Objectives and Key Results", "OKRs", "abbreviation"),
        ("NumPy", "Numpy", "case_variant"),
        ("pandas", "Pandas", "case_variant"),
        ("Matplotlib", "Matplotlb", "typo"),
        ("Terraform", "Terrafom", "typo"),
        ("Kubernetes", "Kubernets", "typo"),
        ("PostgreSQL", "Postgress", "typo"),
        ("Scrum", "Scrum Master", "role_skill_variant"),
        ("Agile", "Agile Methodology", "phrase_variant"),
        ("REST API", "RESTful API", "suffix_variant"),
        ("Unit Testing", "Unit Tests", "inflection_variant"),
        ("Penetration Testing", "Pentesting", "portmanteau"),
        ("Vulnerability Assessment", "Vulnerability Scanning", "synonym"),
        ("Incident Response", "IR", "abbreviation"),
        ("Data Warehousing", "Data Warehouse", "inflection_variant"),
        ("Data Modeling", "Data Modelling", "spelling_uk_us"),
        ("Accessibility", "WCAG Accessibility", "qualified_variant"),
        ("Spring Boot", "SpringBoot", "spacing_variant"),
    ]

    negative_pairs: List[Tuple[str, str, str]] = [
        ("Java", "JavaScript", "lexical_trap"),
        ("Java", "JS", "lexical_trap"),
        ("SQL", "NoSQL", "antonym_prefix"),
        ("C", "C++", "distinct_language"),
        ("C++", "C#", "distinct_language"),
        ("R", "Ruby", "short_token_trap"),
        ("Go", "Django", "substring_trap"),
        ("Git", "GitHub", "tool_vs_platform"),
        ("React", "React Native", "distinct_framework"),
        ("TensorFlow", "PyTorch", "competing_framework"),
        ("AWS", "Azure", "competing_cloud"),
        ("GCP", "AWS", "competing_cloud"),
        ("MySQL", "MongoDB", "distinct_db"),
        ("PostgreSQL", "Snowflake", "distinct_db"),
        ("Docker", "Terraform", "distinct_tool"),
        ("Kubernetes", "Jenkins", "distinct_tool"),
        ("Prometheus", "Grafana", "distinct_tool"),
        ("Splunk", "Wireshark", "distinct_tool"),
        ("Jira", "Figma", "distinct_tool"),
        ("Tableau", "Airflow", "distinct_tool"),
        ("Scikit-learn", "Statsmodels", "distinct_lib"),
        ("pandas", "PySpark", "distinct_lib"),
        ("HTML5", "TypeScript", "distinct_tech"),
        ("CSS3", "Redux", "distinct_tech"),
        ("GraphQL", "PostgreSQL", "suffix_trap"),
        ("FastAPI", "Spring Boot", "distinct_framework"),
        ("Redis", "Kafka", "distinct_infra"),
        ("Ansible", "Vault", "distinct_tool"),
        ("OWASP", "ISO 27001", "distinct_standard"),
        ("SIEM", "IAM", "short_abbrev_trap"),
        ("SOC", "SQL", "short_abbrev_trap"),
        ("ETL", "ELT", "transposition_trap"),
        ("PRD", "KPI", "short_abbrev_trap"),
        ("OKRs", "KPIs", "distinct_concept"),
        ("Agile", "DevOps", "distinct_methodology"),
        ("Linux", "Nginx", "distinct_tech"),
        ("Bash", "Python", "distinct_language"),
        ("Scala", "Java", "distinct_language"),
        ("Jest", "Pytest", "distinct_test_fw"),
        ("Storybook", "Webpack", "distinct_tool"),
        ("BigQuery", "Redshift", "distinct_warehouse"),
        ("dbt", "Airflow", "distinct_tool"),
        ("Microservices", "Monolith", "antonym"),
        ("Cryptography", "Networking", "distinct_domain"),
        ("Firewall", "Wireshark", "distinct_tech"),
        ("User Research", "A/B Testing", "distinct_method"),
        ("Go-to-Market", "Backlog Prioritization", "distinct_pm"),
        ("Roadmapping", "Wireframing", "distinct_pm"),
        ("NumPy", "SciPy", "distinct_lib"),
        ("Keras", "Matplotlib", "distinct_lib"),
        ("NLP", "SQL", "short_abbrev_trap"),
        ("ML", "AI", "distinct_scope"),
        ("CI/CD", "UI/UX", "format_trap"),
        ("TS", "TF", "short_abbrev_trap"),
        ("Py", "R", "short_abbrev_trap"),
        ("K8s", "AWS", "short_abbrev_trap"),
        ("JS", "CSS", "distinct_tech"),
        ("Rust", "Ruby", "prefix_trap"),
        ("Dart", "Spark", "rhyme_trap"),
        ("Hadoop", "Spark", "distinct_engine"),
    ]

    rows = []
    for s1, s2, cat in positive_pairs:
        rows.append({"skill_a": s1, "skill_b": s2, "label": 1, "category": cat})
    for s1, s2, cat in negative_pairs:
        rows.append({"skill_a": s1, "skill_b": s2, "label": 0, "category": cat})
    return pd.DataFrame(rows)


def generate_all_data(output_dir: Path = DATA_DIR, seed: int = RANDOM_SEED) -> None:
    """Generate and save all datasets to disk."""
    set_all_seeds(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    cvs_df = generate_cvs(seed=seed)
    jds_df = generate_jds()
    fb_df = generate_feedback_texts(seed=seed)
    skill_pairs_df = generate_hand_labelled_skill_pairs()

    cvs_df.to_csv(output_dir / "cvs.csv", index=False)
    jds_df.to_csv(output_dir / "jds.csv", index=False)
    fb_df.to_csv(output_dir / "feedback.csv", index=False)
    skill_pairs_df.to_csv(output_dir / "skill_pairs_labelled.csv", index=False)

    # Also save metadata summary
    meta = {
        "seed": seed,
        "num_cvs": len(cvs_df),
        "num_jds": len(jds_df),
        "num_feedback": len(fb_df),
        "num_skill_pairs": len(skill_pairs_df),
        "job_families": JOB_FAMILIES,
    }
    with open(output_dir / "dataset_meta.json", "w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    generate_all_data()
    print("Generated all synthetic datasets in", DATA_DIR)
