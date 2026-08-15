/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        geo: {
          bg: '#0B0F19',       # Deep space background
          sidebar: '#111827',  # Slate sidebar
          accent: '#10B981',   # Geospatial Green
          blue: '#3B82F6',     # Geospatial Blue
          red: '#EF4444',      # Geospatial Red
          slate: '#1F2937'     # Hover Slate
        }
      }
    },
  },
  plugins: [],
}
