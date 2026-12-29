"""
Notification module.
"""

from kite_connect.trading.public_log import mask_addresses_on_actions
from services.notifications.manager import NotificationManager

mask_addresses_on_actions()   # Actions logs are public: the mailer's lines name no recipient there (LOG1)

__all__ = ['NotificationManager']
