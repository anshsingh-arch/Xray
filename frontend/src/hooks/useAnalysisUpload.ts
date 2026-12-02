import { useState } from 'react';

export function useAsyncUpload<T>() {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function run(task: () => Promise<T>): Promise<T | null> {
    setLoading(true);
    setError(null);
    try {
      const result = await task();
      return result;
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Unexpected upload error.';
      setError(message);
      return null;
    } finally {
      setLoading(false);
    }
  }

  return { loading, error, setError, run };
}
