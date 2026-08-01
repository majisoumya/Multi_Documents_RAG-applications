# 🔒 Complete Guide to Setting up HTTPS (SSL) on AWS EC2

To get the secure padlock (HTTPS) on your web application, you must install a Reverse Proxy (Nginx) and generate an SSL Certificate (via Let's Encrypt). This guide walks you through the entire process on your AWS Ubuntu server.

---

## Step 1: Prepare Your Domain Name (Required)
You **cannot** get an SSL certificate for a raw IP address (e.g., `13.233.98.151`). 
1. Purchase a domain name (e.g., `omni-doc.com`).
2. Go to your Domain Registrar's DNS settings.
3. Create an **A Record** pointing your domain to your AWS Elastic IP Address.
4. Wait 10-15 minutes for the DNS to propagate across the internet.

---

## Step 2: Open Port 443 in AWS
By default, AWS blocks HTTPS traffic. You need to open the firewall.
1. Go to your **AWS EC2 Dashboard**.
2. Click on your instance, then go to the **Security** tab and click your **Security Group**.
3. Click **Edit inbound rules** -> **Add rule**.
4. Set **Type** to **HTTPS** (Port 443) and **Source** to **Anywhere-IPv4** (`0.0.0.0/0`).
5. Save rules.

---

## Step 3: Update Your Docker Configuration
Right now, your Next.js container is hogging Port 80. We need to free up Port 80 so Nginx can use it.

1. SSH into your AWS Server.
2. Edit your `docker-compose.yml`:
   ```bash
   nano docker-compose.yml
   ```
3. Change the `frontend` ports from `"80:3000"` to `"3000:3000"`:
   ```yaml
   frontend:
     image: soumyadip0maji/rag-frontend:latest
     ports:
       - "3000:3000"  # Changed from 80:3000
   ```
4. Restart your Docker containers to apply the change:
   ```bash
   sudo docker compose up -d
   ```

---

## Step 4: Install Nginx & Certbot
Now we install Nginx (the web server that will handle the secure connection) and Certbot (the tool that generates free SSL certificates).

Run this on your AWS terminal:
```bash
sudo apt update
sudo apt install nginx certbot python3-certbot-nginx -y
```

---

## Step 5: Configure Nginx to Proxy to Docker
We need to tell Nginx to listen for internet traffic and secretly pass it to your Docker app running on port 3000.

1. Create a new Nginx configuration file:
   ```bash
   sudo nano /etc/nginx/sites-available/omni-doc
   ```
2. Paste the following configuration (replace `your-domain.com` with your actual domain!):
   ```nginx
   server {
       listen 80;
       server_name your-domain.com www.your-domain.com;

       location / {
           proxy_pass http://localhost:3000;
           proxy_http_version 1.1;
           proxy_set_header Upgrade $http_upgrade;
           proxy_set_header Connection 'upgrade';
           proxy_set_header Host $host;
           proxy_cache_bypass $http_upgrade;
       }
   }
   ```
3. Save and exit (`Ctrl+O`, `Enter`, `Ctrl+X`).
4. Enable the configuration and restart Nginx:
   ```bash
   sudo ln -s /etc/nginx/sites-available/omni-doc /etc/nginx/sites-enabled/
   sudo nginx -t
   sudo systemctl restart nginx
   ```
*At this point, if you go to `http://your-domain.com`, your site will load perfectly!*

---

## Step 6: Generate the Free SSL Certificate (HTTPS)
Now for the magic. Certbot will automatically talk to Let's Encrypt, verify you own the domain, generate the cryptographic keys, and rewrite your Nginx configuration to enable HTTPS!

Run this command:
```bash
sudo certbot --nginx -d your-domain.com -d www.your-domain.com
```

**During the installation:**
- It will ask for your email address (for urgent renewal and security notices).
- It will ask you to agree to the Terms of Service (type `Y`).
- It may ask if you want to redirect HTTP traffic to HTTPS. **Choose YES (Option 2)**. This forces anyone who types `http://` to automatically upgrade to `https://`.

---

🎉 **DONE!** 
Refresh your website. You will now see the beautiful **Secure Padlock** icon next to `https://your-domain.com`. 

> [!TIP]
> Let's Encrypt certificates expire every 90 days. But don't worry! Certbot automatically installed a background timer on your AWS server that will seamlessly renew the certificate forever without you doing anything.
