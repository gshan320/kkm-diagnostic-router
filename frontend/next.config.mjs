import os from "node:os";

// This machine's own LAN addresses (e.g. 192.168.x.x). `next dev` prints one of
// them as its "Network" URL, and Next 16 blocks its dev resources (HMR, client
// chunks) for any origin other than localhost unless it is listed here, which
// leaves the page unhydrated: buttons do nothing. Read at startup so a new DHCP
// address only needs a restart, not an edit.
const lanAddresses = Object.values(os.networkInterfaces())
  .flat()
  .filter((a) => a && a.family === "IPv4" && !a.internal)
  .map((a) => a.address);

/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  allowedDevOrigins: lanAddresses,
  env: {
    // Falls back to the local FastAPI default so `npm run dev` works untouched.
    NEXT_PUBLIC_API_BASE: process.env.NEXT_PUBLIC_API_BASE ?? "http://127.0.0.1:8000",
  },
};

export default nextConfig;
