# Taraji Store AI

A full-stack e-commerce platform with an integrated AI/ML layer for smart product recommendations and analytics.

---

## Tech Stack

**Frontend**
- Next.js 16 + React 18
- Tailwind CSS + Radix UI components
- TanStack Query for data fetching
- Chart.js for analytics dashboards

**Backend**
- FastAPI + Uvicorn
- MongoDB via Motor (async driver)
- JWT authentication (python-jose + bcrypt)
- Pydantic v2 for data validation

**ML / Data Science**
- scikit-learn for recommendation models
- NumPy + Matplotlib for data processing and visualization
- joblib for model serialization

**Infrastructure**
- Docker Compose for local orchestration

---

## Project Structure

```
taraji-store-full/
├── backend/        # FastAPI app, ML models, API routes
├── frontend/       # Next.js app, pages, components
├── docker-compose.yml
└── server.py
```

---

## Getting Started

### Prerequisites
- Node.js 18+
- Python 3.10+
- MongoDB instance (local or Atlas)
- Docker (optional)

### Backend

```bash
cd backend
python -m venv venv
venv\Scripts\activate      # Windows
pip install -r requirements.txt
uvicorn app.main:app --reload
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

### Docker

```bash
docker-compose up --build
```

---

## Environment Variables

Copy `.env` files in both `backend/` and `frontend/` and fill in your values (MongoDB URI, JWT secret, API URLs, etc.). Never commit secrets to the repository.

---

## License

MIT
