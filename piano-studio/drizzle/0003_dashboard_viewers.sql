CREATE TABLE `dashboard_access` (
	`subject` text PRIMARY KEY NOT NULL,
	`code` text NOT NULL,
	`requested` integer NOT NULL,
	`approved` integer,
	`label` text
);
--> statement-breakpoint
CREATE UNIQUE INDEX `dashboard_access_code_unique` ON `dashboard_access` (`code`);