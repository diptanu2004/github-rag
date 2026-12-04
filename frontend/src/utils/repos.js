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

export function findRepo(repos, repo_id) {
  return (repos || []).find((r) => r.repo_id === repo_id);
}

// A chat can outlive a repo deleted from the registry. Its id is a meaningless
// md5 prefix, so show a label instead of the hash.
export function repoNameById(repos, repo_id) {
  const match = findRepo(repos, repo_id);
  return match ? repoName(match) : "removed repo";
}

// Titles come from the opening question; repo names already show as chips.
export function chatTitle(chat) {
  if (chat?.title) return chat.title;

  const firstQuestion = chat?.messages?.find((m) => m.role === "user")?.content;
  return firstQuestion ? buildChatTitle(firstQuestion) : "New chat";
}

export function buildChatTitle(question, maxLength = 48) {
  const text = String(question || "")
    .replace(/`+/g, "")
    .replace(/\s+/g, " ")
    .trim();
  if (!text) return "New chat";

  const capitalised = text[0].toUpperCase() + text.slice(1);
  if (capitalised.length <= maxLength) return capitalised;

  // Cut at a word boundary when one is reasonably close to the limit.
  const cut = capitalised.slice(0, maxLength);
  const space = cut.lastIndexOf(" ");
  return `${(space > maxLength * 0.6 ? cut.slice(0, space) : cut).trimEnd()}…`;
}
