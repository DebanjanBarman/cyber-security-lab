import re
import tldextract
from urllib.parse import urlparse
import numpy as np

class URLFeatureExtractor:
    """Extract features from URLs for phishing detection"""
    
    def __init__(self):
        # Suspicious keywords commonly found in phishing URLs
        self.suspicious_keywords = [
            'login', 'verify', 'account', 'update', 'secure', 'banking',
            'confirm', 'signin', 'password', 'credential', 'authenticate',
            'suspend', 'limited', 'urgent', 'verify', 'wallet', 'paypal',
            'ebay', 'amazon', 'apple', 'microsoft', 'alert'
        ]
        
        # Suspicious TLDs often used in phishing
        self.suspicious_tlds = [
            'tk', 'ml', 'ga', 'cf', 'gq', 'xyz', 'top', 'work',
            'click', 'link', 'download', 'racing', 'party'
        ]
    
    def extract_features(self, url):
        """
        Extract all features from a URL
        Returns a dictionary of features
        """
        features = {}
        
        # Clean the URL
        url = url.strip()
        
        # Parse URL components
        try:
            parsed = urlparse(url)
            extracted = tldextract.extract(url)
        except:
            # Return default features if URL parsing fails
            return self._get_default_features()
        
        # Feature 1: URL Length
        features['url_length'] = len(url)
        
        # Feature 2: Number of dots in URL
        features['num_dots'] = url.count('.')
        
        # Feature 3: Presence of '@' symbol
        features['has_at_symbol'] = 1 if '@' in url else 0
        
        # Feature 4: Number of hyphens
        features['num_hyphens'] = url.count('-')
        
        # Feature 5: Number of underscores
        features['num_underscores'] = url.count('_')
        
        # Feature 6: Number of slashes
        features['num_slashes'] = url.count('/')
        
        # Feature 7: Number of question marks
        features['num_question_marks'] = url.count('?')
        
        # Feature 8: Number of equals signs
        features['num_equals'] = url.count('=')
        
        # Feature 9: Has HTTPS
        features['has_https'] = 1 if parsed.scheme == 'https' else 0
        
        # Feature 10: Has HTTP (explicit check)
        features['has_http'] = 1 if parsed.scheme == 'http' else 0
        
        # Feature 11: IP address in URL
        features['has_ip'] = self._has_ip_address(parsed.netloc)
        
        # Feature 12: Digit ratio (proportion of digits in URL)
        features['digit_ratio'] = self._calculate_digit_ratio(url)
        
        # Feature 13: Letter ratio
        features['letter_ratio'] = self._calculate_letter_ratio(url)
        
        # Feature 14: Domain length
        domain = extracted.domain + '.' + extracted.suffix if extracted.suffix else extracted.domain
        features['domain_length'] = len(domain)
        
        # Feature 15: Suspicious TLD
        features['has_suspicious_tld'] = 1 if extracted.suffix in self.suspicious_tlds else 0
        
        # Feature 16: Number of suspicious keywords
        features['num_suspicious_keywords'] = self._count_suspicious_keywords(url.lower())
        
        # Feature 17: Number of subdomains
        subdomain = extracted.subdomain
        features['num_subdomains'] = len(subdomain.split('.')) if subdomain else 0
        
        # Feature 18: Has port number
        features['has_port'] = 1 if parsed.port is not None else 0
        
        # Feature 19: Shortening service (bit.ly, tinyurl, etc.)
        features['is_shortened'] = self._is_shortening_service(extracted)
        
        # Feature 20: Has double slash in path
        path = parsed.path
        features['has_double_slash_in_path'] = 1 if '//' in path else 0
        
        return features
    
    def _has_ip_address(self, netloc):
        """Check if URL contains IP address instead of domain name"""
        # Remove port if present
        host = netloc.split(':')[0]
        
        # IPv4 pattern
        ipv4_pattern = r'^(\d{1,3}\.){3}\d{1,3}$'
        if re.match(ipv4_pattern, host):
            return 1
        
        # IPv6 pattern (simplified)
        if ':' in host and '[' in host:
            return 1
        
        return 0
    
    def _calculate_digit_ratio(self, url):
        """Calculate the ratio of digits in the URL"""
        if len(url) == 0:
            return 0
        digit_count = sum(c.isdigit() for c in url)
        return digit_count / len(url)
    
    def _calculate_letter_ratio(self, url):
        """Calculate the ratio of letters in the URL"""
        if len(url) == 0:
            return 0
        letter_count = sum(c.isalpha() for c in url)
        return letter_count / len(url)
    
    def _count_suspicious_keywords(self, url_lower):
        """Count how many suspicious keywords are in the URL"""
        count = 0
        for keyword in self.suspicious_keywords:
            if keyword in url_lower:
                count += 1
        return count
    
    def _is_shortening_service(self, extracted):
        """Check if domain is a URL shortening service"""
        shortening_services = [
            'bit.ly', 'goo.gl', 'tinyurl.com', 'ow.ly', 't.co',
            'is.gd', 'buff.ly', 'adf.ly', 'short.link'
        ]
        registered_domain = f"{extracted.domain}.{extracted.suffix}" if extracted.suffix else extracted.domain
        return 1 if registered_domain in shortening_services else 0
    
    def _get_default_features(self):
        """Return default features when URL parsing fails"""
        return {
            'url_length': 0,
            'num_dots': 0,
            'has_at_symbol': 0,
            'num_hyphens': 0,
            'num_underscores': 0,
            'num_slashes': 0,
            'num_question_marks': 0,
            'num_equals': 0,
            'has_https': 0,
            'has_http': 0,
            'has_ip': 0,
            'digit_ratio': 0,
            'letter_ratio': 0,
            'domain_length': 0,
            'has_suspicious_tld': 0,
            'num_suspicious_keywords': 0,
            'num_subdomains': 0,
            'has_port': 0,
            'is_shortened': 0,
            'has_double_slash_in_path': 0
        }
    
    def get_feature_names(self):
        """Return list of feature names in order"""
        return [
            'url_length', 'num_dots', 'has_at_symbol', 'num_hyphens',
            'num_underscores', 'num_slashes', 'num_question_marks',
            'num_equals', 'has_https', 'has_http', 'has_ip',
            'digit_ratio', 'letter_ratio', 'domain_length',
            'has_suspicious_tld', 'num_suspicious_keywords',
            'num_subdomains', 'has_port', 'is_shortened',
            'has_double_slash_in_path'
        ]
