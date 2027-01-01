import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Music Dialogue",
  description: "Improvise on piano with AI and save both parts as MIDI.",
  icons: {
    icon: "/favicon.svg",
    shortcut: "/favicon.svg",
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="antialiased">{children}</body>
    </html>
  );
}
