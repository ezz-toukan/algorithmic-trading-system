import smtplib
from email.message import EmailMessage


class EmailNotifier:
    def __init__(self, sender_email: str, app_password: str):
        self.sender_email = sender_email
        self.app_password = app_password

    def send_message(self, receiver_email: str, subject: str, body: str) -> bool:
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = self.sender_email
        msg["To"] = receiver_email
        msg.set_content(body)

        try:
            with smtplib.SMTP("smtp.gmail.com", 587, timeout=30) as smtp:
                smtp.ehlo()
                smtp.starttls()
                smtp.ehlo()
                smtp.login(self.sender_email, self.app_password)
                smtp.send_message(msg)
            return True
        except Exception as e:
            print(f"Email error ({receiver_email}): {e}")
            return False