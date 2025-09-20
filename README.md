# CareerMatchingBot-RAG

> Employer and Job Posting Registration → Each employer enters the job description. The system converts the text into an embedding vector and stores it in the vector database.

> Job Seeker and Resume Registration → The job seeker uploads their resume. The system does the same (converts it into a vector and stores it).

> Matching → When needed, the system uses cosine similarity (or a similar metric) to find the closest resumes to a job posting, or vice versa.

> Current Limitation → In the current version, each employer can only have one job posting, and each job seeker can only have one resume, since IDs are being overwritten.

> Development Solution → To support multiple job postings or resumes, the ID structure needs to change (e.g., user ID + resume/posting number).
