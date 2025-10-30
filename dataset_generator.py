import pandas as pd
import numpy as np

class PhishingDatasetGenerator:
    """Generate a sample phishing detection dataset"""
    
    def __init__(self):
        # Sample legitimate URLs (common trusted websites)
        self.legitimate_urls = [
            'https://www.google.com',
            'https://www.amazon.com',
            'https://www.facebook.com',
            'https://www.youtube.com',
            'https://www.wikipedia.org',
            'https://www.twitter.com',
            'https://www.linkedin.com',
            'https://www.github.com',
            'https://www.stackoverflow.com',
            'https://www.reddit.com',
            'https://www.netflix.com',
            'https://www.apple.com',
            'https://www.microsoft.com',
            'https://www.bbc.com',
            'https://www.cnn.com',
            'https://www.nytimes.com',
            'https://www.dropbox.com',
            'https://www.instagram.com',
            'https://www.spotify.com',
            'https://www.adobe.com',
            'https://www.salesforce.com',
            'https://www.oracle.com',
            'https://www.ibm.com',
            'https://www.paypal.com',
            'https://www.ebay.com',
            'https://www.walmart.com',
            'https://www.target.com',
            'https://www.bestbuy.com',
            'https://www.homedepot.com',
            'https://www.chase.com',
            'https://www.wellsfargo.com',
            'https://www.bankofamerica.com',
            'https://www.usbank.com',
            'https://www.citibank.com',
            'https://www.capitalone.com',
            'https://www.discovercard.com',
            'https://www.americanexpress.com',
            'https://www.gmail.com',
            'https://www.outlook.com',
            'https://www.yahoo.com',
            'https://mail.google.com',
            'https://www.indeed.com',
            'https://www.glassdoor.com',
            'https://www.yelp.com',
            'https://www.tripadvisor.com',
            'https://www.booking.com',
            'https://www.airbnb.com',
            'https://www.expedia.com',
            'https://www.hotels.com',
            'https://www.cnet.com',
            'https://www.techcrunch.com',
            'https://www.wired.com',
            'https://www.theverge.com',
            'https://www.forbes.com',
            'https://www.bloomberg.com',
            'https://www.wsj.com',
            'https://www.usatoday.com',
            'https://www.espn.com',
            'https://www.weather.com',
            'https://www.imdb.com',
        ]
        
        # Sample phishing URLs (fictional examples for demonstration)
        self.phishing_urls = [
            'http://paypal-secure-login.tk/verify',
            'http://amazon-account-update.ml/signin',
            'http://192.168.1.1/admin/login.php',
            'http://apple-verify@malicious.com/account',
            'http://bit.ly/suspicious-link',
            'http://microsoft-update-security.xyz/confirm',
            'http://banking-secure-login.cf/authenticate',
            'http://your-account-suspended.gq/urgent',
            'http://facebook-security-alert.top/verify',
            'http://paypal.com-verify-account.work/login',
            'http://amazon.com-update.click/signin',
            'http://netflix-billing-update.racing/payment',
            'http://apple-icloud-verify.party/unlock',
            'http://google-security-alert.download/verify',
            'http://instagram-verify-account.link/confirm',
            'http://linkedin-account-limited.xyz/restore',
            'http://ebay-seller-alert.tk/update',
            'http://wells-fargo-security.ml/login',
            'http://chase-bank-verify.ga/authenticate',
            'http://microsoft365-signin.cf/credential',
            'http://dropbox-storage-full.gq/upgrade',
            'http://twitter-verify-account.top/confirm',
            'http://paypal-resolve-issue.work/dispute',
            'http://amazon-prize-winner.click/claim',
            'http://apple-account-locked.racing/unlock',
            'http://212.45.67.89/phishing/login.html',
            'http://secure-banking-login.tk//account',
            'http://verify-your-identity.ml?id=12345&token=abc',
            'http://www.paypa1.com/signin',
            'http://www.arnazon.com/account',
            'http://www.micros0ft.com/update',
            'http://www.goog1e.com/security',
            'http://account-verification-required.xyz/now',
            'http://urgent-action-needed.top/suspended',
            'http://confirm-your-email-now.work/verify',
            'http://security-alert-immediate.click/action',
            'http://unusual-activity-detected.racing/review',
            'http://update-payment-method.party/billing',
            'http://verify-account-information.download/data',
            'http://restore-account-access.link/recovery',
            'http://confirm-identity-verification.tk/id',
            'http://banking.secure-login-portal.ml/auth',
            'http://email.verification-required.ga/confirm',
            'http://account.suspended-resolve.cf/restore',
            'http://payment.update-required.gq/method',
            'http://security.alert-action-needed.top/verify',
            'http://signin.account-locked.work/unlock',
            'http://update.credential-expired.click/renew',
            'http://verify.unusual-signin.racing/check',
            'http://confirm.new-device-login.party/authorize',
            'http://www.paypal.com.verify-account.tk/secure',
            'http://amazon.com.customer-service.ml/help',
            'http://apple.com.icloud-support.ga/verify',
            'http://microsoft.com.account-team.cf/update',
            'http://google.com.security-alert.gq/review',
            'http://facebook.com.help-center.top/support',
            'http://netflix.com.billing-support.work/update',
            'http://instagram.com.verify-badge.click/confirm',
            'http://twitter.com.support-team.racing/help',
            'http://linkedin.com.account-help.party/restore',
        ]
    
    def generate_dataset(self, n_samples=1000, balance_ratio=0.5):
        """
        Generate a dataset with legitimate and phishing URLs
        
        Args:
            n_samples: Total number of samples to generate
            balance_ratio: Ratio of phishing samples (0.5 = balanced dataset)
        
        Returns:
            DataFrame with 'url' and 'label' columns (0=legitimate, 1=phishing)
        """
        n_phishing = int(n_samples * balance_ratio)
        n_legitimate = n_samples - n_phishing
        
        # Sample with replacement to get desired number
        phishing_sample = np.random.choice(
            self.phishing_urls, 
            size=n_phishing, 
            replace=True
        )
        
        legitimate_sample = np.random.choice(
            self.legitimate_urls, 
            size=n_legitimate, 
            replace=True
        )
        
        # Create DataFrame
        df_phishing = pd.DataFrame({
            'url': phishing_sample,
            'label': 1
        })
        
        df_legitimate = pd.DataFrame({
            'url': legitimate_sample,
            'label': 0
        })
        
        # Combine and shuffle
        df = pd.concat([df_phishing, df_legitimate], ignore_index=True)
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        return df
    
    def get_dataset_info(self, df):
        """Get information about the dataset"""
        info = {
            'total_samples': len(df),
            'phishing_samples': (df['label'] == 1).sum(),
            'legitimate_samples': (df['label'] == 0).sum(),
            'phishing_ratio': (df['label'] == 1).sum() / len(df),
            'unique_urls': df['url'].nunique()
        }
        return info
