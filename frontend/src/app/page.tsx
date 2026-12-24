import { redirect } from 'next/navigation';

// The old Search page predicted KTC values only. It is kept, unrouted, in
// `_search/SearchPage.tsx`; it also needs `ModelProvider` around it.
export default function Home() {
  redirect('/season');
}
