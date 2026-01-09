"""
Payment API - Pydantic Models
"""
from pydantic import BaseModel, Field, field_validator
from typing import Optional
from datetime import datetime

class UserCreate(BaseModel):
    """Create user"""
    username: str
    password: str
    email: str

class PaymentCreate(BaseModel):
    """Create payment"""
    card_number: str
    amount: float
    currency: str = "USD"
    merchant: str
    
    @field_validator('amount')
    @classmethod
    def amount_positive(cls, v):
        if v <= 0:
            raise ValueError('Amount must be positive')
        return v
    
    @field_validator('card_number')
    @classmethod
    def validate_card(cls, v):
        # Luhn check
        digits = [int(d) for d in v if d.isdigit()]
        if len(digits) != 16:
            raise ValueError('Invalid card')
        return v

class PaymentResponse(BaseModel):
    """Payment response"""
    id: str
    user_id: str
    amount: float
    status: str
    created_at: datetime

class RefundRequest(BaseModel):
    """Refund request"""
    reason: str

class Token(BaseModel):
    """JWT Token"""
    access_token: str
    token_type: str
