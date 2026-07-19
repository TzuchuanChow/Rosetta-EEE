import { Outlet, NavLink } from 'react-router-dom';

const navItems = [
  { to: '/', label: 'Dashboard', icon: '📊' },
  { to: '/upload', label: 'Upload', icon: '📤' },
  { to: '/annotate', label: 'Annotate', icon: '✍️' },
  { to: '/compare', label: 'Compare', icon: '⚖️' },
  { to: '/pipeline', label: 'Pipeline', icon: '🔀' },
  { to: '/media', label: 'Media', icon: '🎬' },
  { to: '/evaluation', label: 'Eval', icon: '📐' },
  { to: '/export', label: 'Export', icon: '📦' },
];

export default function Layout() {
  return (
    <div className="flex min-h-screen">
      <aside className="w-64 bg-white border-r border-gray-200 flex-shrink-0">
        <div className="p-6">
          <h1 className="text-xl font-bold text-gray-900">
            <span className="text-blue-600">EVA</span> English
          </h1>
          <p className="text-xs text-gray-500 mt-1">Language Learning Tool</p>
        </div>
        <nav className="px-3 space-y-1">
          {navItems.map(item => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.to === '/'}
              className={({ isActive }: { isActive: boolean }) =>
                `flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-colors ${
                  isActive
                    ? 'bg-blue-50 text-blue-700'
                    : 'text-gray-600 hover:bg-gray-50 hover:text-gray-900'
                }`
              }
            >
              <span className="text-lg">{item.icon}</span>
              {item.label}
            </NavLink>
          ))}
        </nav>
      </aside>
      <main className="flex-1 overflow-auto">
        <div className="max-w-5xl mx-auto p-8">
          <Outlet />
        </div>
      </main>
    </div>
  );
}
