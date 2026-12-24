export interface Named {
  label(): string
}
export class Parent implements Named {
  label(): string { return "base" }
}
export class Other {
  label(): string { return "other" }
}
