from __future__ import annotations

import uuid
from datetime import date, timedelta

from redis.asyncio import Redis

from src.agents.inquiry.ports import Appointment
from src.agents.inquiry.state import InquiryResult


class MockAppointmentService:
    def __init__(self, redis: Redis):
        self.redis = redis

    async def book(self, result: InquiryResult) -> Appointment:
        appointment_date = date.today() + timedelta(days=1)
        if appointment_date.weekday() == 6:
            appointment_date += timedelta(days=1)
        date_text = appointment_date.isoformat()
        key = f"appointment:seq:{result.department}:{date_text}"
        queue_number = await self.redis.incr(key)
        await self.redis.expire(key, 2 * 24 * 60 * 60)
        return Appointment(
            appointment_id=f"APT{uuid.uuid4().hex[:8].upper()}",
            department=result.department,
            doctor_name=f"{result.department}门诊医生",
            date=date_text,
            time_slot="08:00-12:00",
            fee=30.0,
            queue_number=queue_number,
        )
