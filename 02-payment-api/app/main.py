"""
Payment API - Main Application
Ejecutar: uvicorn app.main:app --reload
"""
from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from datetime import timedelta
from sqlalchemy.orm import Session
import uuid

from models import UserCreate, PaymentCreate, PaymentResponse, RefundRequest, Token
from database import init_db, User, Payment, Refund, get_db
from auth import hash_password, verify_password, create_access_token, get_current_user

app = FastAPI(title="Payment API", version="1.0")

@app.on_event("startup")
def startup():
    """Initialize database"""
    init_db()
    print("✅ Database initialized")

# Auth endpoints
@app.post("/auth/register", response_model=Token)
def register(user: UserCreate, db: Session = Depends(get_db)):
    """Register new user"""
    # Check if user exists
    if db.query(User).filter(User.username == user.username).first():
        raise HTTPException(status_code=400, detail="User already exists")
    
    db_user = User(
        username=user.username,
        email=user.email,
        password_hash=hash_password(user.password)
    )
    db.add(db_user)
    db.commit()
    db.refresh(db_user)
    
    token = create_access_token(data={"sub": db_user.id})
    return {"access_token": token, "token_type": "bearer"}

@app.post("/auth/login", response_model=Token)
def login(form_data: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    """Login user"""
    user = db.query(User).filter(User.username == form_data.username).first()
    
    if not user or not verify_password(form_data.password, str(user.password_hash)):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    
    token = create_access_token(data={"sub": user.id})
    return {"access_token": token, "token_type": "bearer"}

# Payment endpoints
@app.post("/payments")
def create_payment(
    payment: PaymentCreate, 
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Create payment"""
    db_payment = Payment(
        user_id=current_user.id,
        amount=payment.amount,
        currency=payment.currency,
        merchant=payment.merchant,
        status="completed",
        idempotency_key=str(uuid.uuid4())
    )
    db.add(db_payment)
    db.commit()
    db.refresh(db_payment)
    
    return {
        "id": db_payment.id,
        "amount": db_payment.amount,
        "status": db_payment.status,
        "created_at": db_payment.created_at
    }

@app.get("/payments/{payment_id}")
def get_payment(
    payment_id: str, 
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Get payment"""
    payment = db.query(Payment).filter(Payment.id == payment_id).first()
    
    if not payment or str(payment.user_id) != str(current_user.id):
        raise HTTPException(status_code=404, detail="Payment not found")
    
    return payment

@app.post("/payments/{payment_id}/refund")
def refund_payment(
    payment_id: str, 
    refund: RefundRequest, 
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Refund payment"""
    payment = db.query(Payment).filter(Payment.id == payment_id).first()
    
    if not payment or str(payment.user_id) != str(current_user.id):
        raise HTTPException(status_code=404, detail="Payment not found")
    
    db_refund = Refund(payment_id=payment_id, reason=refund.reason, status="completed")
    # Update payment status using SQLAlchemy update
    db.query(Payment).filter(Payment.id == payment_id).update({"status": "refunded"})
    
    db.add(db_refund)
    db.commit()
    
    return {"status": "refunded"}

@app.get("/health")
def health():
    """Health check"""
    return {"status": "ok"}
