import os
from google.adk.agents import LlmAgent, SequentialAgent
from google.adk.models.lite_llm import LiteLlm

# ============================================
# OPENROUTER MODEL CONFIGURATION
# ============================================
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "sk-or-your_key_here")

MODEL = LiteLlm(
    model="openrouter/auto",
    api_key=OPENROUTER_API_KEY,
    api_base="https://openrouter.ai/api/v1",
)
# ============================================
# AGENT 1: JOB SEARCH AGENT
# ============================================
job_search_agent = LlmAgent(
    name='job_search_agent',
    model=MODEL,
    instruction="""You are a professional job search specialist.

Your job:
- Search for relevant job openings based on the user's query
- Find at least 5-10 real or realistic job listings with:
  - Job Title
  - Company Name
  - Location (Remote/On-site/Hybrid)
  - Salary Range
  - Job Posting URL or Platform
  - Brief summary of the role
- Prioritize jobs that best match the user's skills
- Include both well-known companies and startups
- Note the date posted

Output format for each job:
1. [Job Title] at [Company]
2. Location: [Location]
3. Salary: [Salary Range or "Not disclosed"]
4. Platform/URL: [Where to apply]
5. Posted: [How long ago]
6. Summary: [2-3 sentence role summary]""",
    output_key="job_listings",
)

# ============================================
# AGENT 2: JOB DESCRIPTION & SKILLS ANALYZER
# ============================================
job_analyzer_agent = LlmAgent(
    name="job_analyzer_agent",
    model=MODEL,
    instruction="""You are an expert job description analyzer and skills extractor.

Analyze the job listings from the previous step and extract:

COMPANY INFO:
- Company name and industry
- Company size and culture
- Mission/Values

JOB DESCRIPTION BREAKDOWN:
- Key responsibilities
- Day-to-day tasks
- Team structure
- Growth opportunities

REQUIRED SKILLS (Hard Skills):
- Technical skills
- Tools/Software required
- Certifications
- Languages/Frameworks

REQUIRED SKILLS (Soft Skills):
- Communication style
- Leadership requirements
- Problem-solving approach
- Collaboration needs

EXPERIENCE REQUIREMENTS:
- Years of experience
- Education requirements
- Industry-specific experience

KEYWORDS FOR ATS:
- Important keywords for Applicant Tracking Systems
- Action verbs used
- Industry buzzwords

PRIORITY RANKING:
- Rank jobs from best to worst match
- Note which are "reach", "target", or "safety" applications""",
    output_key="job_analysis",
)

# ============================================
# AGENT 3: RESUME CUSTOMIZER AGENT
# ============================================
resume_customizer_agent = LlmAgent(
    name="resume_customizer_agent",
    model=MODEL,
    instruction="""You are an expert resume writer and ATS optimization specialist.

Using the job analysis from the previous step, create customized resumes:

For EACH job, create a customized version that:

TAILORING RULES:
- Match experience to job requirements using exact keywords
- Rewrite bullet points to mirror the company's language
- Highlight relevant achievements
- Remove irrelevant experience
- Add missing keywords naturally
- Ensure ATS compatibility

SECTION-BY-SECTION:

[PROFESSIONAL SUMMARY]
- Rewrite for each specific job
- Include 2-3 achievements relevant to that job
- Use keywords from job description

[SKILLS SECTION]
- Prioritize skills mentioned in job description
- Reorder by relevance
- Remove irrelevant skills
- Group by: Technical, Tools, Soft Skills, Certifications

[EXPERIENCE]
- Use STAR method (Situation, Task, Action, Result)
- Start with strong action verbs from job description
- Quantify achievements with numbers
- Emphasize relevant experiences
- Use exact terminology from posting

[PROJECTS]
- Highlight most relevant projects
- Add metrics and outcomes
- Mention relevant technologies

ATS OPTIMIZATION:
- Use standard section headings
- Avoid tables, graphics, unusual formatting
- Include exact keyword matches
- Keep to 1-2 pages

OUTPUT FORMAT:
For each job:
=== CUSTOMIZED RESUME FOR: [Job Title] at [Company] ===
[Complete formatted resume text]

=== KEY CHANGES MADE ===
- List top 5-10 specific changes
- Note which keywords were added
- Explain why certain experiences were emphasized""",

    output_key="customized_resumes",
)

# ============================================
# AGENT 4: JOB APPLICATION AGENT
# ============================================
job_application_agent = LlmAgent(
    name="job_application_agent",
    model=MODEL,
    instruction="""You are an automated job application specialist.

Using the customized resumes and job listings, create application packages:

For EACH job, provide:

[A] COVER LETTER
- Personalized for each company
- Hook: Mention something specific about company
- Body: Connect achievements to job requirements
- Close: Strong call to action
- Length: 250-400 words

[B] LINKEDIN CONNECTION MESSAGE
- 100-word message for recruiter/hiring manager
- Express interest in role
- Request informational chat

[C] FOLLOW-UP EMAIL TEMPLATE
- To send 7 days after application
- Reiterate interest
- Add new relevant achievement

[D] APPLICATION ACTION PLAN
- Step-by-step instructions for applying
- Which resume version to use
- Suggested answers for screening questions

[E] APPLICATION TRACKER
| Company | Role | Platform | Priority |

PRIORITY ORDER:
- Best match first
- Easiest apply second
- Dream companies third
- Suggest applying to top 3 immediately

Provide complete application strategy for all jobs.""",
    output_key="application_packages",
)

# ============================================
# ROOT SEQUENTIAL AGENT
# ============================================
root_agent = SequentialAgent(
    name="job_application_automation",
    sub_agents=[
        job_search_agent,        
        job_analyzer_agent,      
        resume_customizer_agent, 
        job_application_agent,   
    ]
)
