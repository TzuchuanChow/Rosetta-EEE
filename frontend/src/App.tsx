import { BrowserRouter, Routes, Route } from 'react-router-dom';
import Layout from './components/Layout';
import UploadPage from './pages/UploadPage';
import AnnotatePage from './pages/AnnotatePage';
import PipelinePage from './pages/PipelinePage';
import MediaPage from './pages/MediaPage';
import DashboardPage from './pages/DashboardPage';
import ComparePage from './pages/ComparePage';
import EvaluationPage from './pages/EvaluationPage';
import ExportPage from './pages/ExportPage';

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route path="/" element={<DashboardPage />} />
          <Route path="/upload" element={<UploadPage />} />
          <Route path="/annotate" element={<AnnotatePage />} />
          <Route path="/annotate/:sourceId" element={<AnnotatePage />} />
          <Route path="/pipeline" element={<PipelinePage />} />
          <Route path="/media" element={<MediaPage />} />
          <Route path="/compare" element={<ComparePage />} />
          <Route path="/evaluation" element={<EvaluationPage />} />
          <Route path="/export" element={<ExportPage />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}
