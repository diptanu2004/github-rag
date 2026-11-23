// Repo registry entries only carry a URL and an opaque md5 repo_id, so the
// human-readable name has to be derived from the URL on the frontend.
export function repoName(repo) {
  if (!repo) return "";

  const name = (repo.repo_url || "")
    .replace(/\.git$/, "")
    .replace(/\/+$/, "")
    .split("/")
    .pop();

  if (!name) return repo.repo_id || "";

  // Two repos can share a name when they are indexed at different subdirs.
  return repo.subdir ? `${name}/${repo.subdir}` : name;
}

// Falls back to the raw id so a repo that was deleted from the registry still
// renders something in an old chat.
export function repoNameById(repos, repo_id) {
  const match = (repos || []).find((r) => r.repo_id === repo_id);
  return match ? repoName(match) : repo_id;
}

export function chatTitle(chat, repos) {
  if (chat?.title) return chat.title;

  const firstQuestion = chat?.messages?.find((m) => m.role === "user")?.content;
  if (!firstQuestion) return "New Chat";

  return buildChatTitle(repos, chat.repo_ids, firstQuestion);
}

export function buildChatTitle(repos, repo_ids, question) {
  const names = (repo_ids || []).map((id) => repoNameById(repos, id));
  const trimmed = question.trim();
  const shortened =
    trimmed.length > 60 ? `${trimmed.slice(0, 60).trimEnd()}…` : trimmed;

  return names.length ? `${names.join(", ")} — ${shortened}` : shortened;
}
