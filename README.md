
# 🤖 Agentic AI Blog Writer

A multi-agent AI blogging system built using **LangGraph**, **Hugging Face Large Language Models**, and **Streamlit**. The application automatically plans, generates, and exports high-quality technical blog posts through an agent-based workflow.

This project demonstrates modern **Agentic AI**, **workflow orchestration**, **state management**, and **LLM-powered content generation**.

---

## 🚀 Features

### 🧠 Multi-Agent Architecture

The system uses specialized AI agents for different tasks:

- **Router Agent** – Determines generation strategy
- **Orchestrator Agent** – Creates blog structure and writing plan
- **Worker Agents** – Generate blog sections in parallel
- **Reducer Agent** – Merges sections and prepares final output

### ✨ Core Capabilities

- AI-powered blog generation
- Automated content planning
- Parallel section writing
- Structured outputs using Pydantic
- Markdown export support
- Downloadable ZIP bundles
- Blog history management
- Streamlit-based interactive UI
- Image placeholder planning
- Stateful workflow execution with LangGraph

---

## 🏗️ System Architecture

```text
User Topic
     │
     ▼
┌─────────────┐
│ Router Agent│
└──────┬──────┘
       ▼
┌───────────────┐
│ Orchestrator  │
│ Agent         │
└──────┬────────┘
       ▼
┌─────────────────────────┐
│ Parallel Worker Agents  │
│ Generate Blog Sections  │
└──────────┬──────────────┘
           ▼
┌────────────────────┐
│ Reducer Agent      │
│ Merge + Format     │
└─────────┬──────────┘
          ▼
 Markdown Blog Output
```

---

## 🛠️ Tech Stack

### AI & Agent Framework

- LangGraph
- Hugging Face Inference API
- Qwen 2.5 72B Instruct
- Prompt Engineering

### Backend

- Python
- Pydantic
- Python Dotenv

### Frontend

- Streamlit
- Pandas

### Output

- Markdown Generation
- ZIP Export
- Content Planning

---

## 📂 Project Structure

```bash
AI-Blog-Writer/
│
├── bwa_backend_hf.py          # LangGraph multi-agent workflow
├── bwa_frontend_hf.py         # Streamlit UI
├── requirements.txt          # Dependencies
├── test.py                   # Testing utilities
│
├── tech_trends_weekly_may_18_2026.md
├── top_tech_news_and_innovations_of_the_week.md
│
├── README.md
└── .gitignore
```

---

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/gopaljee302/AI-Blog-Writer.git
cd AI-Blog-Writer
```

### 2. Create Virtual Environment

```bash
python -m venv venv
```

### 3. Activate Virtual Environment

#### Windows

```bash
venv\Scripts\activate
```

#### Linux / macOS

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🔑 Environment Variables

Create a `.env` file in the project root:

```env
HUGGINGFACEHUB_ACCESS_TOKEN=your_huggingface_token

HF_MODEL=Qwen/Qwen2.5-72B-Instruct
```

### Get Hugging Face Token

Visit:

https://huggingface.co/settings/tokens

Generate a token and add it to your `.env` file.

---

## ▶️ Running the Application

Start the Streamlit frontend:

```bash
streamlit run bwa_frontend_hf.py
```

The application will launch in your browser.

---

## 🔄 Agent Workflow

### Router Agent

Analyzes the user topic and decides:

- Closed Book Mode
- Hybrid Mode
- Open Book Mode

### Orchestrator Agent

Creates:

- Blog title
- Audience profile
- Writing tone
- Content structure
- Section objectives

### Worker Agents

Generate blog content in parallel:

- Introduction
- Main concepts
- Examples
- Best practices
- Conclusion

### Reducer Agent

Responsible for:

- Combining sections
- Formatting markdown
- Image planning
- Exporting final output

---

## 📝 Example Topics

Generate blogs on topics such as:

- Building AI Agents with LangGraph
- Retrieval-Augmented Generation (RAG)
- MCP Protocol Explained
- AI Engineering Roadmap
- Multi-Agent Systems
- LLMOps Best Practices
- Latest AI Industry Trends

---

## 📊 Skills Demonstrated

### Artificial Intelligence

- Agentic AI
- Generative AI
- Prompt Engineering
- LLM Integration

### Backend Development

- Workflow Orchestration
- State Management
- API Integration
- Graph-Based Execution

### Software Engineering

- Python Development
- Streamlit Applications
- Data Modeling
- System Design

---

## 🔮 Future Enhancements

- Real-time web search integration
- RAG-powered blog generation
- Citation generation
- SEO optimization
- PDF export
- Multi-language support
- Vector database integration
- AI image generation

---

## 📸 Screenshots

### Home Page

Add screenshot here:

```markdown
![Home Page](screenshots/home.png)
```

### Generated Blog

```markdown
![Generated Blog](screenshots/blog.png)
```

---

## 👨‍💻 Author

### Gopal Jee

**Aspiring AI Engineer | Generative AI Developer**

GitHub: https://github.com/gopaljee302

LinkedIn: https://www.linkedin.com/in/aaryan-raj-29668024b

---

## 📄 Resume Project Description

**Agentic AI Blog Writer | LangGraph, Hugging Face, Streamlit, Python**

- Developed a multi-agent content generation platform using LangGraph with Router, Orchestrator, Worker, and Reducer agents.
- Integrated Hugging Face LLMs for automated technical blog creation and structured content planning.
- Implemented parallel section generation, stateful workflow orchestration, and markdown export functionality.
- Built an interactive Streamlit interface for blog generation, visualization, and content management.

---

## ⭐ Support

If you found this project useful:

- ⭐ Star the repository
- 🍴 Fork the project
- 🛠️ Contribute improvements

---

## 📜 License

This project is licensed under the MIT License.

Feel free to use, modify, and distribute it for educational and personal projects.
